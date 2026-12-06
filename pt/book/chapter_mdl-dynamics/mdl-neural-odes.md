<!--en:3ec0ae36-->
# EDOs Neurais, Adjuntos e Fluxos Contínuos

<!--en:61c098a0-->
Um bloco residual soma uma correção à sua entrada, assim como faz um passo do método de Euler (:numref:`sec_mdl-euler-runge-kutta`). Se uma rede residual (:numref:`sec_resnet`) é a solução numérica de uma equação diferencial, o que ganhamos ao adotar a própria equação como modelo, e quanto isso custa?

<!--en:280e6a9e-->
A modelagem generativa oferece uma resposta. A máxima verossimilhança precisa da densidade daquilo que o modelo produz. Um fluxo normalizador é uma rede invertível, de modo que essa densidade decorre da fórmula de mudança de variáveis. Essa fórmula exige o determinante da jacobiana da rede em cada amostra: uma matriz com $3072$ linhas para uma imagem colorida de $32\times32$ pixels. Em tempo contínuo, o determinante transforma-se em um traço, e o traço pode ser estimado com uma única passagem reversa.

<!--en:e28a9e26-->
Uma *EDO neural* :cite:`Chen.Rubanova.Bettencourt.ea.2018` adota a própria equação como modelo: uma equação diferencial $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ cujo campo é uma rede e cuja solução em um instante final é a saída. Treiná-la e calcular sua densidade reduzem-se, em ambos os casos, a integrar mais uma equação ao lado do estado. No treinamento, trata-se da equação *adjunta*, desenvolvida pelo controle ótimo na década de 1950 para investigar como o custo de uma trajetória varia com seus controles :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`. Para a densidade, trata-se da integral do traço da jacobiana.

<!--en:7323cb06-->
Comparado a uma pilha residual discreta, o modelo ganha um mapa invertível, um número de passos que deixa de fazer parte da definição do modelo, um gradiente que dispensa o armazenamento das ativações intermediárias e uma densidade calculável. Cada ganho traz uma ressalva, e esta seção mede todas as quatro: um fluxo na reta não consegue trocar dois pontos de posição, um campo treinado fica atrelado ao seu solucionador, o gradiente calculado sem armazenar estados deriva numericamente, e o traço barato tem ruído.

<!--en:039fa3d0-->
Treinamos um modelo desse tipo através de um solucionador, deduzimos o adjunto e acompanhamos uma densidade ao longo do fluxo. Os resultados essenciais a guardar são as equações adjuntas e a regra do traço da :eqref:`eq_mdl-ode-instant-cov`, sobre a qual repousam as verossimilhanças dos modelos de difusão; quem quiser apenas o segundo pode começar diretamente na :numref:`sec_mdl-continuous-normalizing-flows`. Nada mais adiante depende da subseção sobre memória e deriva numérica.

<!--en:a4c4b28f-->
As células abaixo treinam através dos passos de Euler e RK4 da :numref:`sec_mdl-euler-runge-kutta`: o laço `solve` executa $N$ passos de tamanho $T/N$, e um $T$ negativo integra o campo para trás no tempo. A verificação do adjunto, mais adiante, utiliza a espiral $\mathbf A$, seu ponto inicial $\mathbf{x}_0$ e a exponencial matricial $e^{\mathbf Cs}=\mathbf Ve^{\boldsymbol\Lambda s}\mathbf V^{-1}$ da :numref:`sec_mdl-odes-solvers`.

<!--en:004b65b2-->
## EDOs Neurais

<!--en:94a4b39f-->
Uma EDO neural é o que uma rede residual se torna quando sua profundidade se transforma em tempo contínuo.

<!--en:206b61be-->
### De Blocos Residuais a um Modelo Contínuo

<!--en:fcc08f69-->
Coloque um bloco residual :cite:`He.Zhang.Ren.ea.2016` ao lado de um passo de Euler explícito da EDO $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$:

<!--en:dc80332b-->
Com $h=1$ e $\mathbf{f}(\cdot,t_l)=\mathbf{f}_{\boldsymbol\theta_l}$, as duas atualizações têm exatamente a mesma fórmula. Uma ResNet cujos blocos têm pesos distintos corresponde, portanto, a um campo dependente do tempo amostrado nos instantes das camadas e integrado pelo método de Euler com passos unitários (a :numref:`fig_mdl-dyn-resnet-as-euler` ilustra o caso em que todos os blocos compartilham um mesmo campo). Seu horizonte é sua profundidade: dez blocos integram o campo até o tempo $10$.

<!--en:e3318bb5-->
![Esquerda: uma pilha de blocos residuais que compartilham um mesmo campo, cada um somando o ramo aprendido a um atalho identidade. Direita: as mesmas atualizações lidas como passos de Euler explícito de tamanho $h=1$, ao lado do fluxo exato do mesmo campo, do qual elas se afastam gradualmente.](../img/mdl-dyn-resnet-as-euler.svg)

<!--en:3fa3454f-->
Para tomar o limite contínuo, fixe o horizonte $T$, mantenha um único vetor de parâmetros $\boldsymbol\theta$ para todos os instantes e faça os passos encolherem. Na linguagem de camadas, a rede fica mais profunda enquanto cada camada corrige menos. (O campo ainda pode depender de $t$: a rede recebe $t$ como entrada adicional, e é assim que um único vetor de parâmetros atende blocos distintos.) Com $N$ passos de tamanho $h=T/N$ nos instantes $t_n=nh$,

<!--en:8f3c7b5b-->
A convergência decorre do limite de erro de Euler da :numref:`sec_mdl-euler-runge-kutta`: para um campo suave e lipschitziano em $\mathbf{x}$, o iterado de Euler após $N$ passos fica a $O(h)$ da solução exata. A **EDO neural** é o objeto limite: o modelo cuja saída é a solução $\mathbf{x}(T)$ de $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ com $\mathbf{x}(0)=\mathbf{x}_0$. Os parâmetros definem o campo; o solucionador (Euler, RK4 ou um método adaptativo) é uma escolha feita depois, que altera o mapa calculado, seu custo e seu erro, mas não o modelo em si.

<!--en:78e1b1f8-->
O mapa exato e o mapa calculado podem diferir qualitativamente, e não apenas em precisão. O campo $\dot{x}=-x$ tem fluxo exato $\Phi_t(x)=e^{-t}x$, uma bijeção de $\mathbb{R}$ para todo $t$. Um passo de Euler com $h=1$ calcula $x+1\cdot(-x)=0$, colapsando todas as entradas em zero. O mapa exato, em contraste, é uma bijeção sempre que o campo é contínuo em $t$ e globalmente lipschitziano em $\mathbf{x}$: integrar o campo para trás a partir de $\mathbf{x}(T)$ é novamente um problema com solução única, e essa solução conduz de volta ao ponto inicial (:numref:`sec_mdl-ode-existence-uniqueness`).

<!--en:8d4b2254-->
### Preservação de Ordem na Reta

<!--en:d41344bf-->
A invertibilidade é um ganho, mas também uma restrição. Será uma EDO neural ao menos tão expressiva quanto a pilha residual da qual surgiu? Na reta real, não é — e uma figura mostra imediatamente por quê. No plano $(t,x)$, trajetórias de um campo lipschitziano nunca se cruzam; duas trajetórias que trocassem $-1$ e $1$ de posição teriam de se encontrar pelo caminho (painel (a) da :numref:`fig_mdl-dyn-flow-order`).

<!--en:1e2e2419-->
![(a) Na reta, trajetórias de um campo lipschitziano nunca se cruzam (aqui $\dot x=-x$), de modo que o mapa no instante $T$ preserva a ordem; o par tracejado que troca $-1$ e $1$ exigiria duas soluções passando pelo mesmo ponto. (b) O passo residual $x+f(x)$ com $f(x)=-2x$ troca os pontos em um único passo: trata-se de um passo de Euler com $hL=2$, não de um fluxo. (c) Uma dimensão extra remove a obstrução: a rotação por $\pi$ leva $(x,0)$ até $(-x,0)$ ao longo de semicírculos que passam um pelo outro sem se encontrar (cores como em (b)).](../img/mdl-dyn-flow-order.svg)

<!--en:44369b70-->
**Proposição (fluxos em $\mathbb{R}$ preservam a ordem).** *Seja $f(x,t)$ contínua em $t$ e globalmente lipschitziana em $x$, e denote por $\Phi_t(x)$ a solução no instante $t$ iniciada em $x$ no instante $0$. Então, para todo $T>0$, o mapa $\Phi_T$ é estritamente crescente.*

<!--en:5f08ee53-->
**Demonstração.** Sejam $x<y$ e suponha $\Phi_T(x)\ge\Phi_T(y)$. A função $g(t)=\Phi_t(y)-\Phi_t(x)$ é contínua com $g(0)>0$ e $g(T)\le0$; pelo teorema do valor intermediário, $g(s)=0$ para algum $s\in(0,T]$, isto é, as duas trajetórias se encontram no instante $s$ em um ponto $z$. Reverta agora o tempo a partir de $s$. Ambas as trajetórias revertidas $\tau\mapsto\Phi_{s-\tau}(x)$ e $\tau\mapsto\Phi_{s-\tau}(y)$ resolvem o mesmo problema de valor inicial $\dot{w}=-f(w,s-\tau)$, $w(0)=z$, cujo campo continua sendo lipschitziano. Pelo teorema de Picard–Lindelöf, esse problema tem solução única; logo, as duas trajetórias revertidas coincidem e, em $\tau=s$, isso implica $x=y$, uma contradição. $\blacksquare$

<!--en:566fb035-->
A demonstração apoia-se em uma única ideia: aplicar unicidade em sentido reverso a partir do instante de encontro. Como consequência, nenhuma EDO neural em $\mathbb{R}$ realiza $x\mapsto-x$: esse mapa envia $-1$ em $1$ e $1$ em $-1$, invertendo sua ordem.

<!--en:b5c7fc25-->
O bloco residual $x+f(x)$ com $f(x)=-2x$ o realiza em um único passo (painel (b) da :numref:`fig_mdl-dyn-flow-order`). Esse bloco equivale ao passo de Euler com $h=1$ de $\dot{x}=-2x$, cujo fluxo exato $e^{-2t}x$ jamais inverte a ordem. As duas afirmações são compatíveis porque um passo de Euler $x+hf(x)$ de um campo com constante de Lipschitz $L$ só tem garantia de ser crescente quando $hL<1$: para $x>y$,

<!--en:9e0d45eb-->
que é positivo quando $hL<1$. Aqui $hL=2$, de modo que o passo discreto pode inverter a ordem. Um passo finito não é um fluxo contínuo, e a proposição não o restringe.

<!--en:7765bd2c-->
Basta uma dimensão adicional para eliminar a obstrução. O campo de rotação $\dot{\mathbf{x}}=\mathbf K\mathbf{x}$ da :numref:`sec_mdl-odes-solvers`, com $\mathbf K=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$, tem fluxo $e^{s\mathbf K}=\cos s\,\mathbf{I}+\sin s\,\mathbf K$, que gira o plano pelo ângulo $s$. Executado $\pi$ vezes mais rápido, como $\dot{\mathbf{x}}=\pi \mathbf K\mathbf{x}$, seu mapa em tempo um é

<!--en:ebcc7ca2-->
Ele transporta $(x,0)$ até $(-x,0)$ ao longo de semicírculos, permitindo que as trajetórias passem umas pelas outras no plano sem se encontrar (painel (c) da :numref:`fig_mdl-dyn-flow-order`). Acrescentar dimensões dessa maneira chama-se *aumento de dimensão* (augmentation) :cite:`Dupont.Doucet.Teh.2019`: a entrada $x$ é imersa como $(x,0)$, o fluxo evolui no plano e lê-se a primeira coordenada ao final. Um fluxo é um rearranjo contínuo do espaço, e em uma reta não há espaço para dois pontos cruzarem um pelo outro.

<!--en:e1d42208-->
### Treinando Através do Solucionador

<!--en:d63fc094-->
A passagem direta de uma EDO neural é um laço de $N$ passos do solucionador. A maneira direta de treiná-la é *discretizar e depois diferenciar*: inserir o solucionador no grafo computacional, calcular a perda em $\mathbf{x}_N$ e retropropagar através dos passos desenrolados. Com Euler como solucionador, o programa equivale a uma ResNet de $N$ blocos que compartilham o mesmo conjunto de pesos, de modo que a diferenciação automática usual o treina diretamente.

<!--en:47a782d9-->
Experimentemos essa abordagem em uma tarefa deliberadamente simples: levar $64$ pontos do círculo unitário até os pontos correspondentes da elipse centrada em $(1.5,0)$ com semieixos $1.2$ e $0.4$, combinando um estiramento e uma translação. O fluxo exato do campo afim $\dot{\mathbf{x}}=\mathrm{diag}(\ln1.2,\ln0.4)\,\mathbf{x}+\mathbf{c}$ realiza essa transformação sem erro para uma escolha adequada de $\mathbf{c}$, de modo que qualquer erro observado não virá da inexistência de solução. O campo treinado continuará atingindo os alvos quando integrado com alta precisão, ou apenas com os dez passos usados durante o treinamento? No primeiro caso, o treinamento encontrou um fluxo; no segundo, apenas um programa de dez passos.

<!--en:659806cd-->
O campo possui uma camada oculta de $32$ unidades tanh, a perda é o erro quadrático médio nos pontos finais, e o Adam (:numref:`sec_mdl-adaptive-stochastic-methods`) executa as iterações em lote completo de $0$ a $400$ com taxa de aprendizado $0.05$, reduzida para $0.005$ nas últimas cem. Treinamos duas vezes a partir dos mesmos pesos iniciais: uma vez através de $N=10$ passos de Euler de tamanho $h=0.1$, e outra vez através de dez passos de RK4, que avalia o campo quatro vezes por passo.

<!--en:09607c16-->
Com o círculo de origem `X0_ring`, a elipse-alvo `X1_ring` e a inicialização compartilhada `seed` fixados, `train` ajusta o campo vetorial `net` de duas camadas `tanh` retropropagando através de 10 passos de `solve(step, net, X, 1.0, 10)` para cada solucionador em `solvers`:

<!--en:8ad0ddf1-->
Ambas as perdas caem da ordem de um para menos de $10^{-5}$. Julgados pela perda na qual foram treinados, os dois campos parecem igualmente bons.

<!--en:11fc4897-->
Seguem-se dois testes. O primeiro faz nossa pergunta diretamente: integre cada campo treinado com seu próprio solucionador usando $N=100$ e $N=1000$ passos ($Nh=1$ em todos os casos). Quanto maior $N$, mais próximo o mapa calculado fica do fluxo contínuo exato em tempo um daquele campo. Antes de executar a célula, tente prever o efeito sobre os dois erros finais. O segundo teste avalia a invertibilidade, o primeiro ganho da nossa lista: leve o campo treinado com Euler por $N$ passos à frente e depois $N$ passos para trás, medindo a que distância da partida termina a viagem de ida e volta. Um fluxo exato devolveria cada ponto exatamente à sua posição inicial.

<!--en:0f72bf5b-->
Comece pela viagem de ida e volta, na última coluna. Ela erra a partida por cerca de $0.055$ em $N=10$, $0.0055$ em $N=100$ e $0.00055$ em $N=1000$: dez vezes menos para cada aumento de dez vezes no número de passos. Cada par formado por um passo direto e um passo reverso de Euler deixa um resíduo de ordem $h^2$, e $N$ desses pares somam $O(h)$, a ordem de Euler. Executar o campo para trás desfaz o fluxo exato, mas só desfaz o programa de Euler no limite $h\to0$. Um programa de Euler com $hL<1$ até possui inversa exata, pois cada passo individual é então uma bijeção (Exercício :exref:`ex_mdl-odes-solvers-residual-logdet`), mas essa inversa é composta de passos implícitos, e não de passos explícitos de Euler com $-h$.

<!--en:6114031a-->
Vejamos agora os erros nos pontos finais. Com o número de passos usado no treinamento, ambos os campos chegam a poucos milésimos dos alvos. Surpreendentemente, passos mais finos pioram o campo treinado com Euler: seu erro *sobe* para cerca de $0.02$ e depois estaciona. O treinamento ajustou o programa de dez passos. O fluxo exato em tempo um daquele campo, aproximado por $N=1000$, termina a $0.02$ dos alvos — menos de $2\%$ do semieixo maior da elipse: o campo define um fluxo próximo de seu programa de dez passos, mas não igual a ele.

<!--en:83c02613-->
Já o campo treinado com RK4 imprime o mesmo erro com dez, cem e mil passos. Dez passos de RK4 já calculam o fluxo de um campo tão suave até os dígitos exibidos; assim, ajustar o programa ajustou o próprio fluxo, deixando livre a escolha do número de passos após o treinamento. Um campo treinado através de um solucionador grosseiro aprende um programa; um campo treinado através de um solucionador preciso aprende um fluxo.

<!--en:373f1702-->
Essa precisão, porém, precisa ser paga em todas as iterações do treinamento. Treinar através do RK4 avalia o campo quarenta vezes por iteração e retropropaga pelas quarenta avaliações; com Euler, são dez. Cem passos de Euler ou um solucionador de segunda ordem apenas mudariam essa contagem. A alternativa é retirar completamente o solucionador do laço de treinamento: ajustar o campo por regressão direta sobre alvos conhecidos em forma fechada, com uma única avaliação do campo por exemplo, de modo que o objeto ajustado seja um fluxo desde o início. É assim que a :numref:`sec_mdl-score-matching-diffusion-flow` e a :numref:`sec_mdl-flow-matching-transport` aprendem seus campos.

<!--en:6a8a6f37-->
## O Método Adjunto

<!--en:2d0e6275-->
O treinamento nos entregou o gradiente do programa de dez passos, mas vimos que o programa e o fluxo são mapas distintos. Seus gradientes também diferem? E é possível calcular o gradiente do fluxo quando nenhum programa finito calcula o fluxo exatamente?

<!--en:b0560b32-->
Sim, por uma ideia já contida na diferenciação em modo reverso. O modo reverso propaga a derivada da perda em relação às ativações de uma camada de trás para a frente, camada por camada; a :numref:`subsec_mdl-backpropagation` a chamou de adjunto de um nó. O método adjunto transporta essa mesma grandeza para trás no tempo, atribuindo um nó $\mathbf{x}(t)$ a cada instante. Seu objeto central é o *estado adjunto* $\mathbf{a}(t)=\partial\mathcal{L}/\partial\mathbf{x}(t)$, o gradiente da perda em relação ao estado no instante $t$, que obedece à sua própria equação diferencial linear.

<!--en:ca9aa749-->
### O Caso Escalar

<!--en:9f081418-->
Antes do enunciado geral, desenvolvamos até o fim um exemplo em que todas as grandezas têm forma fechada. Tome $\dot{x}=\theta x$ com $x(0)=x_0$ e a perda $\mathcal{L}=\tfrac12x(T)^2$ no ponto final. Diretamente, $x(T)=e^{\theta T}x_0$, de modo que $\partial x(T)/\partial\theta=T\,x(T)$ e

<!--en:58badf27-->
Com $\theta=T=x_0=1$, isso vale $e^2=7.389$.

<!--en:ee57688a-->
O adjunto chega ao mesmo número por outro caminho. Uma perturbação $\delta$ aplicada ao estado no instante $t$ cresce para $e^{\theta(T-t)}\delta$ no instante $T$ e altera a perda em $x(T)\,e^{\theta(T-t)}\delta$; logo, $a(t)=e^{\theta(T-t)}x(T)$. Esse adjunto resolve a EDO $\dot{a}=-\theta a$ para trás a partir do valor final $a(T)=x(T)$, que é a derivada da perda $\ell(x)=\tfrac12x^2$ em $x(T)$. Uma variação $\delta\theta$ no parâmetro altera a velocidade em $x(t)\,\delta\theta$ em cada instante, pois $\partial f/\partial\theta=x$, e o adjunto converte cada um desses pequenos impulsos em variação na perda. Somando ao longo do tempo,

<!--en:15085c72-->
O integrando é constante: $x$ cresce para a frente, $a$ encolhe pelo mesmo fator quando lido para a frente, e seu produto permanece igual a $x(T)^2$ (:numref:`fig_mdl-dyn-adjoint-timeline`). O gradiente é a área sob essa curva horizontal.

<!--en:655bfd40-->
![O adjunto escalar para $\dot x=\theta x$ em $\theta=1$, $x_0=1$, $T=1$: o estado cresce para a frente, o adjunto é integrado para trás a partir do gradiente da perda $a(1)=x(1)$, e o produto dos dois permanece constante; o gradiente em relação ao parâmetro é a área sombreada, $Tx(T)^2=e^2$.](../img/mdl-dyn-adjoint-timeline.svg)

<!--en:e26f1e92-->
### As Equações Adjuntas

<!--en:dfed7c73-->
O caso geral mantém exatamente a estrutura do escalar: um adjunto integrado para trás a partir do gradiente da perda e um gradiente paramétrico que integra o adjunto contra $\partial\mathbf{f}/\partial\boldsymbol\theta$.

<!--en:baa5bc0e-->
**Proposição (as equações adjuntas).** *Seja $\mathbf{f}$ continuamente diferenciável em $\mathbf{x}$ e $\boldsymbol\theta$, seja $\mathbf{x}(t)$ a solução de $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},\boldsymbol\theta,t)$ (o campo $\mathbf{f}_{\boldsymbol\theta}$, com seus parâmetros explicitados como argumento) em $[0,T]$ a partir de um $\mathbf{x}(0)$ fixo, e seja $\mathcal{L}=\ell(\mathbf{x}(T))$ para uma $\ell$ diferenciável. Então o estado adjunto satisfaz a EDO linear*

<!--en:edd4527b-->
*integrada para trás a partir de $T$, e o gradiente em relação aos parâmetros é a integral*

<!--en:be73ad5f-->
*com ambas as derivadas parciais avaliadas ao longo da trajetória $(\mathbf{x}(t),\boldsymbol\theta,t)$* :cite:`Chen.Rubanova.Bettencourt.ea.2018`.

<!--en:a7705efa-->
**Demonstração (variacional).** Perturbe os parâmetros por um $\delta\boldsymbol\theta$ infinitesimal. Como $\mathbf{f}$ é de classe $C^1$, a solução é diferenciável em $\boldsymbol\theta$, e a perturbação de primeira ordem $\delta\mathbf{x}(t)$ da trajetória obedece à *linearização* da dinâmica (diferencie a EDO em $\boldsymbol\theta$ aplicando a regra da cadeia):

<!--en:f85d4ed7-->
Defina $\mathbf{a}(t)$ pela EDO reversa da :eqref:`eq_mdl-ode-adjoint` e diferencie o produto interno $\mathbf{a}^\top\delta\mathbf{x}$:

<!--en:e1f11d93-->
Os termos de acoplamento com o estado se cancelam — a EDO adjunta foi definida justamente para que isso acontecesse. Integre de $0$ até $T$, usando $\delta\mathbf{x}(0)=\mathbf{0}$ na extremidade esquerda:

<!--en:261acfaf-->
O lado esquerdo vale $\nabla\ell(\mathbf{x}(T))^\top\delta\mathbf{x}(T)=\delta\mathcal{L}$, a variação de primeira ordem da perda; o lado direito é linear em $\delta\boldsymbol\theta$ com coeficiente dado pela :eqref:`eq_mdl-ode-adjoint-grad`. Resta identificar $\mathbf{a}$ com o estado adjunto: repita o argumento com $\delta\boldsymbol\theta=\mathbf{0}$ e uma perturbação $\delta\mathbf{x}(s)$ injetada no instante $s$; o produto $\mathbf{a}^\top\delta\mathbf{x}$ é então constante em $[s,T]$, logo $\delta\mathcal{L}=\mathbf{a}(T)^\top\delta\mathbf{x}(T)=\mathbf{a}(s)^\top\delta\mathbf{x}(s)$, mostrando que a solução da :eqref:`eq_mdl-ode-adjoint` é de fato $\partial\mathcal{L}/\partial\mathbf{x}(s)$. $\blacksquare$

<!--en:bae1c200-->
A EDO reversa é linear em $\mathbf{a}$, tendo como matriz a jacobiana transposta. Cada passo seu calcula $\mathbf{a}^\top\partial\mathbf{f}/\partial\mathbf{x}$, um único produto vetor–jacobiana, ao custo de uma passagem em modo reverso através de $\mathbf{f}$ (:numref:`sec_mdl-matrix-calculus-autodiff`). Essa mesma passagem entrega $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$, o integrando do gradiente paramétrico, qualquer que seja o número de parâmetros. (Um campo ReLU é apenas $C^1$ por partes, de modo que a proposição não o cobre formalmente, embora a diferenciação automática ainda diferencie o solucionador desenrolado trecho a trecho. Ativações suaves como tanh ou GELU satisfazem a hipótese.)

<!--en:5556e8f7-->
### Retropropagação como Adjunto Discreto

<!--en:1b4ded32-->
Podemos agora colocar a retropropagação pelo programa de Euler lado a lado com a EDO adjunta, linha por linha. Para abreviar as fórmulas, suponha o campo autônomo e escreva $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ para sua jacobiana. Diferencie o programa $\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}(\mathbf{x}_n,\boldsymbol\theta)$ pela regra da cadeia, com $\mathbf{a}_n=\partial\mathcal{L}/\partial\mathbf{x}_n$. A jacobiana de um passo é $\mathbf{I}+h\mathbf J(\mathbf{x}_n)$, logo

<!--en:1bcdbd46-->
Compare essa expressão com um passo explícito de Euler da EDO adjunta da :eqref:`eq_mdl-ode-adjoint` indo de $t_{n+1}$ de volta para $t_n$:

<!--en:cca13e9b-->
As duas atualizações diferem apenas no ponto em que a jacobiana é avaliada: no início $\mathbf{x}_n$ do passo direto ou ao seu final $\mathbf{x}_{n+1}$. A soma na :eqref:`eq_mdl-ode-discrete-adjoint` é uma regra dos retângulos para a integral da :eqref:`eq_mdl-ode-adjoint-grad`. Assim, retropropagar por um solucionador fornece um *adjunto discreto*, enquanto aplicar um solucionador à EDO adjunta fornece o *adjunto contínuo* discretizado. A literatura chama essas duas vias de discretizar e depois otimizar — o “discretizar e depois diferenciar” do nosso experimento anterior — e otimizar e depois discretizar :cite:`Kidger.2022`. A primeira produz o gradiente exato do programa executado; a segunda aproxima o gradiente do fluxo contínuo e, para Euler, os dois gradientes diferem em primeira ordem em $h$. De tudo nesta subseção, essa é a mensagem principal a reter.

<!--en:e8df48fa-->
O exemplo escalar exibe ambos os gradientes de imediato. Para $\dot{x}=\theta x$, o programa de Euler é $x_N=(1+h\theta)^Nx_0$, de modo que $\partial x_N/\partial\theta=Nh(1+h\theta)^{N-1}x_0=T\,x_N/(1+h\theta)$ e o adjunto discreto fornece $\partial\mathcal{L}/\partial\theta=T\,x_N^2/(1+h\theta)$. Com $\theta=T=x_0=1$, isso dá $6.116$ para $N=10$, $7.244$ para $N=100$ e $7.374$ para $N=1000$, frente ao valor exato $e^2=7.389$. As diferenças $1.27$, $0.145$ e $0.0148$ caem dez vezes a cada aumento de dez vezes em $N$.

<!--en:1a36c9c6-->
O campo em espiral da :numref:`sec_mdl-odes-solvers`, $\dot{\mathbf{x}}=\mathbf A\mathbf{x}$ com $\mathbf A=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$, permite a mesma verificação em duas dimensões com todos os ingredientes em forma fechada. Para um campo linear, a jacobiana vale $\mathbf A$ em todos os pontos, fazendo as duas recursões acima coincidirem. Resta apenas medir o erro de ambas em relação ao fluxo contínuo, quando estados, adjunto e soma são todos calculados por Euler.

<!--en:d975588e-->
Tome $\boldsymbol\theta$ como os elementos de $\mathbf A$ e $\mathcal{L}=\tfrac12\|\mathbf{x}(T)\|^2$. A trajetória é $e^{\mathbf At}\mathbf{x}_0$, o adjunto é $\mathbf{a}(t)=e^{\mathbf A^\top(T-t)}\mathbf{x}(T)$ (a solução de $\dot{\mathbf{a}}=-\mathbf A^\top\mathbf{a}$) e, como $\partial\mathbf{f}/\partial A_{ij}=x_j\mathbf{e}_i$, o gradiente da :eqref:`eq_mdl-ode-adjoint-grad` reduz-se a $\partial\mathcal{L}/\partial \mathbf A=\int_0^T\mathbf{a}(t)\,\mathbf{x}(t)^\top dt$.

<!--en:6bc091a1-->
A célula escreve manualmente a varredura reversa da :eqref:`eq_mdl-ode-discrete-adjoint` para $T=2$. Sua primeira linha de saída confere essa varredura contra diferenças finitas centrais do mesmo programa com $N=1000$ passos, atestando apenas que a varredura foi implementada sem erro. A distância que realmente importa é aquela até o gradiente do fluxo exato: para medi-la, a célula avalia a integral do adjunto contínuo pela regra do trapézio em $2000$ subintervalos, usando $\mathbf{a}$ e $\mathbf{x}$ dados pela exponencial matricial, e a compara com o adjunto discreto em três números de passos.

<!--en:5288d26e-->
A varredura coincide com as diferenças finitas até cerca de $10^{-10}$, a própria precisão das diferenças finitas. Sua distância até o gradiente do fluxo contínuo cai de $2.9\times10^{-2}$ para $2.8\times10^{-3}$ e $2.8\times10^{-4}$: dez vezes menor a cada aumento de dez vezes em $N$, tal como no caso escalar.

<!--en:96b45bd4-->
### Memória e Deriva Numérica

<!--en:1ae882e5-->
A EDO adjunta precisa de $\mathbf{x}(t)$ em cada passo reverso, pois é ali que a jacobiana é avaliada. Há duas maneiras de fornecê-lo: armazenar os estados diretos, como faz a retropropagação, gastando memória proporcional a $N$; ou reintegrar $\dot{\mathbf{x}}=\mathbf{f}$ para trás a partir de $\mathbf{x}(T)$ junto com $\mathbf{a}$, mantendo o consumo de memória constante em $N$ ao preço de mais uma avaliação do campo por passo. A segunda opção parece boa demais para ser verdade, e o exemplo mais simples mostra por quê: ela amplifica erros.

<!--en:3b047a94-->
Para $\dot{x}=-\lambda x$ com $\lambda>0$, a integração reversa resolve $\dot{x}=+\lambda x$. Um erro absoluto $\delta$ no estado armazenado $x(T)$ cresce, portanto, para $e^{\lambda T}\delta$ ao chegar a $t=0$.

<!--en:0549bb3b-->
Qual é o tamanho típico de $\delta$? Imagine um estado com dois modos: um decai à taxa rápida $\lambda=50$, como no exemplo rígido da :numref:`sec_mdl-stiffness-implicit`, e o outro quase não se move. Suponha que o modo rápido aponte ao longo de uma diagonal, contaminando todas as coordenadas. No instante $T$, o modo rápido já desapareceu, as coordenadas armazenadas têm ordem um e a precisão dupla arredonda cada uma delas em torno de $10^{-16}$. O arredondamento não distingue modos: parte do erro projeta-se na direção rápida, dando $\delta\approx10^{-16}$. O estado inicial reconstruído erra então por $2.7\times10^{-11}$ em $T=0.25$, por $7\times10^{-6}$ em $T=0.5$ e por $5\times10^{5}$ em $T=1$, superando o próprio estado. Um número em precisão dupla guarda cerca de dezesseis dígitos, e um fator $e^{50}\approx5\times10^{21}$ exige cinco dígitos a mais do que ele possui. O Exercício :exref:`ex_mdl-odes-solvers-backward-reconstruction` mede esse crescimento.

<!--en:967a9b07-->
Na espiral, cujos autovalores têm parte real $-0.5$, o fator ao longo de $T=2$ é apenas $e$. Um fluxo fortemente contrativo na ida torna-se fortemente expansivo na volta, de modo que a reintegração economiza memória ao preço de deriva numérica. Para campos rígidos, o salvamento seletivo de ativações (*checkpointing*, :numref:`subsec_mdl-checkpointing`) é a escolha mais robusta: armazena o estado apenas em alguns checkpoints e recalcula os estados intermediários *para a frente* a partir do checkpoint imediatamente anterior, sem jamais integrar contra o fluxo. Com um checkpoint a cada $\sqrt N$ passos, a varredura reversa retém cerca de $2\sqrt N$ estados — $63$ em vez de $1000$ para $N=1000$ — ao custo de apenas uma passagem direta extra.

<!--en:8359a983-->
Temos assim três rotas até um gradiente. Qual escolheríamos? Retropropagação através do solucionador, combinada com checkpoints quando a memória for escassa: ela retorna o gradiente exato do programa efetivamente executado. O adjunto contínuo é o limite para o qual esse gradiente converge e a fórmula ideal para análise teórica. Reintegrar o estado para trás fica como último recurso, restrito a campos não rígidos.

<!--en:bf80cdb3-->
## Fluxos Normalizadores Contínuos

<!--en:5216900a-->
Uma EDO neural move pontos. Um modelo generativo treinado por máxima verossimilhança precisa também informar quão provável é cada saída que produz; por isso, passamos agora a acompanhar uma densidade ao longo do fluxo.

<!--en:aab8ecf9-->
### Densidade ao Longo de um Fluxo

<!--en:d9b3f234-->
Transportar amostras através de um fluxo o transforma em um gerador: sorteie $\mathbf{x}(0)$ de uma densidade simples $p_0$ e integre. Treinar um gerador assim por máxima verossimilhança exige a densidade do resultado final. Um *fluxo normalizador* é uma rede invertível treinada dessa forma, cuja densidade decorre da fórmula de mudança de variáveis da :numref:`sec_mdl-joint-distributions`: para um mapa diferenciável invertível $\mathbf{g}$ com jacobiana $\mathbf J_{\mathbf{g}}$,

<!--en:781ca0e0-->
A log-densidade diminui pelo logaritmo do fator pelo qual $\mathbf{g}$ expande volumes perto de $\mathbf{x}$. Um fluxo normalizador composto de muitas camadas precisa de um log-determinante por camada e por amostra. Um determinante geral custa $O(d^3)$ operações — cerca de $2\times10^{10}$ para o $d=3072$ de uma imagem colorida $32\times32$. Por isso, fluxos discretos restringem suas camadas a jacobianas triangulares, cujo determinante é o produto da diagonal, ou a perturbações de posto baixo da identidade, como $\det(\mathbf{I}+\mathbf{u}\mathbf{v}^\top)=1+\mathbf{v}^\top\mathbf{u}$, ambas com custo $O(d)$.

<!--en:86f7c172-->
Em tempo contínuo, a fórmula se simplifica. Comece em uma dimensão: o campo $\dot{x}=\theta x$ em $\mathbb{R}$ tem fluxo $\Phi_t(x)=e^{\theta t}x$, que estica todo intervalo pelo fator $e^{\theta t}$. Uma densidade transportada pelo fluxo é dividida por esse estiramento, de modo que $\log p_t(x(t))=\log p_0(x_0)-\theta t$ e $\tfrac{d}{dt}\log p_t(x(t))=-\theta$. O número $\theta$ é a jacobiana $1\times1$ do campo e, portanto, também seu traço.

<!--en:99fdb001-->
A espiral serve como exemplo recorrente em duas dimensões. Seu fluxo $e^{\mathbf At}=e^{-t/2}e^{t\mathbf K}$ combina uma rotação com uma contração por $e^{-t/2}$ (:numref:`sec_mdl-odes-solvers`). Um disco é levado em outro disco com raio multiplicado por $e^{-t/2}$; logo, sua área é multiplicada por $e^{-t}$ e a densidade ao longo de cada trajetória cresce por $e^{t}$. Aqui $\operatorname{tr}\mathbf A=-1$, de modo que a taxa de variação da log-densidade volta a ser o negativo do traço. A :numref:`fig_mdl-dyn-divergence-volume` ilustra esse efeito ao lado de um campo que preserva área e de outro que a expande: o disco mais escuro da espiral, em $t=1.2$, tem $e^{-1.2}\approx0.30$ da área do mais claro.

<!--en:d39f283b-->
![Um disco de amostras transportado pelos fluxos exatos de três campos lineares, exibido em $t=0$, $0.6$ e $1.2$ (tons mais escuros indicam instantes posteriores); a linha pontilhada mostra a trajetória do centro. A densidade ao longo de uma trajetória varia pelo fator $e^{-t\operatorname{tr}\mathbf A}$: sobe onde o fluxo contrai (esquerda, a espiral), permanece constante na sela preservadora de área mesmo mudando de forma (centro) e cai onde o fluxo expande (direita).](../img/mdl-dyn-divergence-volume.svg)

<!--en:a7f839ca-->
### A Mudança Instantânea de Variáveis

<!--en:70769ca4-->
Ambos os exemplos anteriores eram lineares e, em ambos, a log-densidade variou à taxa dada pelo negativo do traço. O caso geral exige apenas um fato sobre determinantes: ao longo de um passo curto, o mapa de fluxo fica próximo da identidade, e o determinante de uma matriz próxima da identidade é governado por seu traço.

<!--en:ecf0cd39-->
**Lema.** *Para qualquer matriz quadrada $\mathbf J$, $\det(\mathbf{I}+h\mathbf J)=1+h\operatorname{tr}\mathbf J+O(h^2)$.*

<!--en:53f0f366-->
**Demonstração.** A fórmula por permutações (:numref:`subsec_mdl-determinant-general`) escreve o determinante como uma soma com sinal, sobre todas as permutações, de produtos contendo um elemento de cada linha e de cada coluna. Qualquer permutação diferente da identidade escolhe pelo menos dois elementos fora da diagonal, cada um de ordem $O(h)$, contribuindo portanto com $O(h^2)$. Já a permutação identidade contribui com $\prod_i(1+hJ_{ii})=1+h\sum_iJ_{ii}+O(h^2)$. $\blacksquare$

<!--en:3e83488d-->
**Proposição (mudança instantânea de variáveis).** *Seja $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$ com $\mathbf{f}$ continuamente diferenciável em $(\mathbf{x},t)$ e globalmente lipschitziana em $\mathbf{x}$, de modo que cada mapa de fluxo $\Phi_t$ seja uma bijeção de classe $C^1$ com inversa $C^1$ (a solução de um campo $C^1$ é $C^1$ em relação ao valor inicial :cite:`Hairer.Norsett.Wanner.1993`, e a inversa executa o campo para trás). Seja $\mathbf{x}(0)\sim p_0$ para uma densidade positiva diferenciável $p_0$. Então a densidade $p_t$ de $\mathbf{x}(t)$ existe, é positiva e, ao longo de cada trajetória,* :cite:`Chen.Rubanova.Bettencourt.ea.2018`

<!--en:9f2ca7b2-->
**Demonstração.** A densidade existe pela :eqref:`eq_mdl-ode-discrete-cov` aplicada à bijeção $\Phi_t$, sendo positiva porque $p_0$ é positiva e a jacobiana de um mapa com inversa diferenciável é não singular. Ao longo de um intervalo curto, o fluxo avança pelo mapa $\Phi_{t\to t+h}(\mathbf{x})=\mathbf{x}+\int_t^{t+h}\mathbf{f}(\mathbf{x}(s),s)\,ds$. Diferenciando em $\mathbf{x}$ e usando a continuidade de $\mathbf J$, sua jacobiana é $\mathbf{I}+h\mathbf J+o(h)$, em que $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ é avaliada em $(\mathbf{x}(t),t)$ e $o(h)$ representa termos que se anulam mais rápido que $h$. Aplique a :eqref:`eq_mdl-ode-discrete-cov` a esse passo e expanda pelo Lema, que acomoda a perturbação: trocar $h\mathbf J$ por $h\mathbf J+o(h)$ altera o determinante apenas por $o(h)$. Para $h$ pequeno, o determinante fica próximo de $1$, sendo positivo, o que permite dispensar o módulo:

<!--en:66f6e58c-->
usando $\log(1+u)=u+O(u^2)$. Subtraia $\log p_t(\mathbf{x}(t))$, divida por $h$ e faça $h\to0$. $\blacksquare$

<!--en:533ac7dd-->
As hipóteses parecem mais pesadas do que são: pedem apenas que cada mapa de fluxo seja uma bijeção suave, o que um campo com ativações suaves e lipschitzianas como tanh já garante. Todo o conteúdo da proposição está na única linha com o traço.

<!--en:2ebe0b4b-->
O traço da jacobiana é o *divergente* $\nabla\cdot\mathbf{f}$ do campo, a taxa local com que o fluxo expande volume. Onde o campo afasta amostras ($\operatorname{tr}\mathbf J>0$), a log-densidade ao longo de cada trajetória cai; onde as comprime, ela sobe. Integrar a :eqref:`eq_mdl-ode-instant-cov` ao longo de uma trajetória fornece

<!--en:fb553e40-->
A soma de log-determinantes por camada de um fluxo discreto transformou-se em uma integral de traços. Um modelo que a calcula, integrando o par $(\mathbf{x},\log p)$ com qualquer solucionador de EDO, é um **fluxo normalizador contínuo** (CNF) :cite:`Chen.Rubanova.Bettencourt.ea.2018`, sem exigir restrição arquitetural alguma sobre $\mathbf{f}$. Para avaliar a densidade de um ponto dado $\mathbf{x}(T)$, integre o campo para trás a partir dele até $\mathbf{x}(0)$, acumule o traço pelo caminho e leia $p_0$ na chegada. É assim que se calculam verossimilhanças em modelos de difusão (:numref:`sec_diffusion-design-space`). Nada na fórmula privilegia um sentido do tempo: os geradores da :numref:`sec_mdl-score-matching-diffusion-flow` e da :numref:`sec_mdl-flow-matching-transport` colocam o ruído no instante final e os dados em $t=0$, e a mesma fórmula os atende.

<!--en:f988200a-->
Para um campo linear, a integral do traço vale $t\operatorname{tr}\mathbf A$, e comparar a :eqref:`eq_mdl-ode-cnf-likelihood` com a :eqref:`eq_mdl-ode-discrete-cov` para o mapa $e^{\mathbf At}$ fornece $\log\det e^{\mathbf At}=t\operatorname{tr}\mathbf A$. Para uma matriz diagonalizável $\mathbf A=\mathbf V\boldsymbol\Lambda \mathbf V^{-1}$, a identidade também decorre em uma linha a partir dos autovalores,

<!--en:8998433d-->
e a comparação entre as duas fórmulas a estabelece para toda matriz $\mathbf A$.

<!--en:df06a3de-->
A proposição acompanha uma trajetória por vez. Enunciada para toda a densidade simultaneamente, essa mesma lei é a equação da continuidade da mecânica dos fluidos, que a :numref:`sec_mdl-fokker-planck-probability-flow` deduz junto com o termo acrescentado pelo ruído.

<!--en:0ca8b110-->
### Verificando a Integral do Traço

<!--en:40874600-->
Um campo linear é um teste fraco para a proposição: seu traço é constante, reduzindo a integral a $t\operatorname{tr}\mathbf A$. Um campo não linear oferece um teste genuíno, pois seu traço varia ao longo do caminho. Considere o campo plano $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)$ com $8$ unidades ocultas e pesos aleatórios. Sua jacobiana e seu traço são explícitos:

<!--en:c12583f6-->
pela propriedade cíclica $\operatorname{tr}\big(\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1\big)=\operatorname{tr}\big(\mathrm{diag}(\mathbf{s})\,\mathbf W_1\mathbf W_2\big)$. A célula integra o par $(\mathbf{x},\int\operatorname{tr}\mathbf J\,dt)$ com RK4 até $T=1$, guardando a trajetória. Ela imprime o menor e o maior traço encontrados pelo caminho e, em seguida, compara a integral com $\log|\det D\Phi_T|$, em que a jacobiana $D\Phi_T$ do mapa de fluxo é aproximada por diferenças finitas centrais aplicadas ao próprio mapa de fluxo.

<!--en:2b35f98d-->
O traço de fato varia: a primeira linha exibe o intervalo que ele percorre ao longo da trajetória. A largura desse intervalo depende do sorteio dos pesos — valores de um décimo ou mais são típicos, e em alguns sorteios o intervalo contém zero, de modo que o fluxo expande área em um trecho e a comprime em outro. Ainda assim, a integral e o log-determinante concordam em oito dígitos ou mais, no limite da precisão do solucionador e das diferenças finitas. Nada na proposição dependia de linearidade.

<!--en:4394988b-->
### O Estimador de Traço de Hutchinson

<!--en:baad29a4-->
A fórmula explícita para $\operatorname{tr}\mathbf J$ acima explorou a estrutura de uma única camada oculta. Em uma rede geral, o traço exige os $d$ elementos da diagonal de $\mathbf J$, o que custa $d$ passagens em modo reverso, uma por coordenada. O traço já reduziu um determinante de custo $O(d^3)$ para $d$ passagens; uma projeção aleatória reduz essas $d$ passagens a uma só, retornando uma estimativa não viesada porém ruidosa :cite:`Hutchinson.1989`.

<!--en:a6b9d35a-->
**Proposição (estimador de Hutchinson).** *Para qualquer matriz $\mathbf M\in\mathbb{R}^{d\times d}$ e qualquer vetor aleatório $\boldsymbol\epsilon\in\mathbb{R}^d$ tal que $\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top]=\mathbf{I}$, como um vetor gaussiano padrão ou um vetor de Rademacher com elementos independentes $\pm1$ de igual probabilidade,*

<!--en:3074738e-->
**Demonstração.** $\mathbb{E}[\boldsymbol\epsilon^\top \mathbf M\boldsymbol\epsilon]
=\mathbb{E}[\operatorname{tr}(\mathbf M\boldsymbol\epsilon\boldsymbol\epsilon^\top)]
=\operatorname{tr}(\mathbf M\,\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top])
=\operatorname{tr}(\mathbf M)$, pela propriedade cíclica do traço e por sua linearidade, que permite comutá-lo com a esperança. $\blacksquare$

<!--en:1fd7b7eb-->
O estimador acessa $\mathbf J$ apenas por meio de $\boldsymbol\epsilon^\top \mathbf J$, um único produto vetor–jacobiana — equivalente a uma passagem em modo reverso por $\mathbf{f}$ usando $\boldsymbol\epsilon$ como semente —, sem nunca montar a jacobiana completa. Para o campo de uma camada oculta, o produto escreve-se explicitamente como

<!--en:c53f2a8c-->
e custa aproximadamente o mesmo que avaliar $\mathbf{f}$. Um CNF avalia um produto desse tipo a cada avaliação do campo, de modo que calcular a verossimilhança acrescenta apenas uma passagem reversa por avaliação do campo. Esse é o método batizado de FFJORD por :citet:`Grathwohl.Chen.Bettencourt.ea.2018`.

<!--en:a2050259-->
A proposição garante que a média sobre muitas sondas converge para o traço, mas não diz quão rápido — e, quando usamos uma única sonda, essa é toda a questão. Escrevendo $\mathbf S=(\mathbf J+\mathbf J^\top)/2$, uma sonda de Rademacher tem variância $2\sum_{i\ne j}S_{ij}^2$, enquanto uma sonda gaussiana tem variância $2\sum_{i,j}S_{ij}^2$, a mesma soma incluindo a diagonal (Exercício :exref:`ex_mdl-odes-solvers-hutchinson-variance`). O traço enxerga apenas a diagonal de $\mathbf J$, e o ruído de uma sonda de Rademacher vem apenas do que está fora dela.

<!--en:5ed4ca9a-->
Testemos o estimador em um campo em $d=50$ cujo traço sabemos prever: uma parte aleatória de uma camada oculta com $64$ unidades tanh somada a uma tração linear para a origem, $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)-\mathbf{x}$. Sua jacobiana é $\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$, de modo que a tração contribui com $-50$ para o traço e a parte aleatória com um número de ordem um. A tração também soma $-\boldsymbol\epsilon^\top\boldsymbol\epsilon$ a cada estimativa. Para uma sonda de Rademacher, essa parcela vale exatamente $-50$, e todo o ruído provém da parte aleatória. Já para uma sonda gaussiana, $\boldsymbol\epsilon^\top\boldsymbol\epsilon$ é ele próprio aleatório, e as duas fórmulas de variância quantificam esse custo extra: elas diferem pelo termo diagonal $2\sum_iS_{ii}^2$ e, como aqui cada $S_{ii}=J_{ii}$ está próximo de $-1$, a variância de uma sonda gaussiana deve superar a de uma sonda de Rademacher em cerca de $2\cdot50=100$. A célula sorteia $m=1000$ sondas de cada tipo e calcula cada $\boldsymbol\epsilon^\top\mathbf J$ em modo reverso.

<!--en:28dcd5a5-->
Avaliamos agora o produto vetor–jacobiana em modo reverso $\boldsymbol\epsilon_k^\top \mathbf{J}$ em `x` para todas as $m = 1000$ sondas de Rademacher (`E`) e gaussianas (`E_gauss`), comparando as estimativas resultantes do traço $\boldsymbol\epsilon_k^\top \mathbf{J}\boldsymbol\epsilon_k$ e seus desvios padrão por sonda única com o traço exato `tr_tanh - d`:

<!--en:c4fc66f0-->
Ambas as médias ficam a poucos erros padrão do traço exato, como se espera de estimadores não viesados. Uma única sonda de Rademacher apresenta desvio padrão de cerca de $5$, um décimo do traço: uma única passagem reversa localiza o traço com erro relativo de dez por cento, onde o cálculo exato exigiria $50$ passagens. Já uma sonda gaussiana tem desvio padrão de cerca de $11$, e $11^2-5^2=96$, bem próximo dos $100$ previstos. Sondas de Rademacher nunca são mais ruidosas e, neste exemplo, são muito mais silenciosas.

<!--en:87424c23-->
Esses dez por cento pertencem a este campo específico, não ao estimador em geral. Sem a tração linear para a origem, toda estimativa de Rademacher se deslocaria em exatamente $+50$: o desvio padrão continuaria valendo $5$, mas o traço teria ordem um, e uma única sonda não diria quase nada sobre ele. A qual dos dois regimes um modelo em alta dimensão se assemelha é o tema do Exercício :exref:`ex_mdl-odes-solvers-hutchinson-variance`.

<!--en:f0b08144-->
Uma verossimilhança exige mais do que um único traço: exige a integral $\int_0^T\operatorname{tr}\mathbf J\,dt$ ao longo de uma trajetória, com uma estimativa por passo do solucionador, e as sondas podem ser fornecidas de duas maneiras — uma única sonda mantida fixa durante toda a integração, ou uma sonda nova sorteada a cada passo. O que devemos esperar? Uma sonda fixa enxerga a soma $\sum_nh\,\mathbf J(\mathbf x_n)$ como uma única matriz e estima seu traço uma só vez, mantendo o ruído de uma única estimativa qualquer que seja $N$. Sondas novas cometem erros independentes, cada um ponderado por $h=1/N$, fazendo o ruído da soma cair como $1/\sqrt N$. A próxima célula acompanha uma trajetória de Euler do mesmo campo até $T=1$ com $N=10$, $100$ e $1000$ passos, repetindo cada política $200$ vezes com sondas de Rademacher e usando o produto explícito acima para $\boldsymbol\epsilon^\top\mathbf J$.

<!--en:913446d5-->
A integral exata volta a ficar próxima de $-50$, e as médias das duas políticas concordam com ela dentro do erro amostral: ambas são não viesadas. As dispersões seguem a previsão teórica: uma sonda fixa apresenta desvio padrão de cerca de $5$ a $6$ para todo $N$, enquanto sondas novas ficam entre $1.5$ e $1.8$ em $N=10$, entre $0.5$ e $0.6$ em $N=100$ e logo abaixo de $0.2$ em $N=1000$ — em cada linha, o valor da sonda fixa dividido por $\sqrt N$.

<!--en:d6fa6158-->
Sondas novas são cerca de trinta vezes menos ruidosas em $N=1000$ pelo mesmo custo. Por que alguém manteria a sonda fixa? Porque uma sonda fixa preserva para o solucionador uma equação diferencial ordinária determinística. Com $\boldsymbol\epsilon$ fixo, a estimativa $\boldsymbol\epsilon^\top\mathbf J(\mathbf{x})\boldsymbol\epsilon$ é uma função determinística e suave do estado: qualquer solucionador se aplica, um método adaptativo consegue controlar seu erro, e as equações adjuntas fornecem o gradiente. Com uma sonda nova a cada avaliação, o lado direito vira ruído, e um solucionador que comparasse duas avaliações para ajustar seu passo estaria comparando dois sorteios aleatórios. Nossa célula pôde usar sondas novas porque seus passos de Euler estavam fixados de antemão. O FFJORD mantém a sonda fixa — e convive com o ruído.

<!--en:9e9bfc2e-->
O treinamento convive bem com esse ruído porque nunca precisa de uma verossimilhança exata em cada ponto, apenas de uma estimativa não viesada. Como o estimador entra linearmente na log-verossimilhança, tanto a log-verossimilhança estimada quanto seu gradiente permanecem não viesados, e a otimização por gradiente estocástico não pede mais do que isso (:numref:`sec_mdl-stochastic-gradient-methods`). O ruído das sondas se dilui na média sobre o minilote e ao longo das iterações, exatamente como o próprio ruído de amostragem do minilote. O que uma única sonda fixa não entrega é a verossimilhança confiável de um ponto individual: um erro de $5$ na log-verossimilhança equivale a errar a densidade por um fator $e^5\approx150$; para avaliação pontual, toma-se a média sobre muitas sondas, sorteiam-se sondas novas sobre uma grade fixa de passos ou calcula-se o traço exato.

<!--en:879b4963-->
Todo o ruído desta seção esteve confinado às nossas sondas; as trajetórias em si permaneceram determinísticas. Um modelo de difusão injeta ruído novo diretamente no estado a cada passo, e incrementos que escalam como $\sqrt{h}$ quebram as expansões de Taylor nas quais esta seção se apoiou. Integrar uma equação desse tipo requer um cálculo próprio (:numref:`sec_mdl-sdes`).

<!--en:30ac03ff-->
## Resumo

<!--en:96efdf57-->
Um bloco residual é um passo de Euler, e um único campo com passos cada vez menores define uma EDO neural, cujo fluxo exato é invertível e cujo número de passos fica a cargo de um solucionador. Ambos os ganhos têm limites: em $\mathbb{R}$, um fluxo preserva a ordem — de modo que $x\mapsto-x$ exige uma segunda dimensão —, e um campo treinado através de dez passos de Euler ajusta o programa de dez passos, enquanto um treinado através de RK4 ajusta o fluxo ao preço de quatro vezes mais avaliações do campo. O gradiente de uma perda sobre $\mathbf{x}(T)$ é a integral de $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$ ao longo da trajetória, onde o adjunto $\mathbf{a}$ resolve uma EDO linear para trás a partir de $\nabla\ell(\mathbf{x}(T))$; retropropagar por Euler é exato para o programa discreto e fica a $O(h)$ desse gradiente contínuo. Reintegrar o estado para trás economiza memória, mas amplifica um erro armazenado por $e^{\lambda T}$ em um modo que decai à taxa $\lambda$. Ao longo de uma trajetória, vale $\tfrac{d}{dt}\log p_t=-\operatorname{tr}\mathbf J$: um traço onde um fluxo discreto exige um determinante. O estimador de Hutchinson obtém esse traço a partir de um único produto vetor–jacobiana por sonda, sem viés, mas com um ruído que se dilui no treinamento e permanece em uma única avaliação pontual de verossimilhança.

<!--en:2294243a-->
## Exercícios

<!--en:858e94b6-->
1. [code] **O que um fluxo não consegue representar.** ● Duas trajetórias de um campo com constante de Lipschitz $L$ satisfazem $e^{-Lt}\|\mathbf{x}-\mathbf{y}\|\le\|\Phi_t(\mathbf{x})-\Phi_t(\mathbf{y})\|\le e^{Lt}\|\mathbf{x}-\mathbf{y}\|$ (Exercício :exref:`ex_mdl-odes-solvers-trajectory-separation` da :numref:`sec_mdl-odes-solvers`), e a :numref:`subsec_mdl-flow-order` mostrou que nenhum fluxo em $\mathbb{R}$ inverte a ordem :cite:`Dupont.Doucet.Teh.2019`.
    1. Seja $d=1$. Use o limite inferior para dar uma segunda demonstração de que $\Phi_T$ é estritamente crescente e mostre que $\Phi_T(1)-\Phi_T(-1)\ge2e^{-LT}$. Qual das duas afirmações — ordem ou distância — a proposição do texto fornece, e qual exige o limite métrico?
    1. O exemplo de treinamento leva os pontos do círculo $(0,\pm1)$, distantes $2$ entre si, até $(1.5,\pm0.4)$, distantes $0.8$ entre si. Mostre que o fluxo exato em tempo $T$ de um campo com constante de Lipschitz $L$ só pode fazer isso se $LT\ge\ln2.5\approx0.92$, ao passo que o eixo maior, esticado de $2$ para $2.4$, impõe apenas $LT\ge\ln1.2$. Um campo tanh de uma camada oculta satisfaz $L\le\|\mathbf W_2\|_2\|\mathbf W_1\|_2$, pois $\tanh$ é $1$-lipschitziana. Calcule esse limite para o campo treinado com RK4 e verifique a desigualdade.
    1. Imirja $\mathbb{R}$ em $\mathbb{R}^2$ via $x\mapsto(x,0)$. Mostre que todo campo linear $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ cujo mapa em tempo um envia $(x,0)$ em $(-x,0)$ para todo $x$ satisfaz $e^{\mathbf C}=-\mathbf{I}$. *Dica: um autovalor $-1$ de $e^{\mathbf C}$ vem de um autovalor $\mu$ de $\mathbf C$ com $e^{\mu}=-1$, que não pode ser real.* Encontre um campo desse tipo cujas trajetórias sejam elipses em vez de círculos.
    1. Altere a célula de treinamento para ajustar o mapa $x\mapsto-x$ em $64$ pontos igualmente espaçados de $[-1,1]$ com um campo de dimensão de entrada e saída $1$ e $N=10$ passos de Euler. O que o modelo treinado produz como saída, e por que a perda estaciona em um valor que você pode prever antes de treinar? Repita com um campo de dimensão $2$, entradas $(x,0)$ e a perda calculada sobre a primeira coordenada.
    1. Treine o modelo unidimensional mais uma vez com $N=1$ e $h=1$, avaliando-o em seguida com $N=1$ e com $N=100$ passos de tamanho $h=0.01$. Relacione os dois resultados à proposição e à condição $hL<1$.
   :exlabel:`ex_mdl-odes-solvers-flow-expressivity`

<!--en:673b0e48-->
1. **Adjunto com perda integrada no percurso.** ● As equações adjuntas da :eqref:`eq_mdl-ode-adjoint` e da :eqref:`eq_mdl-ode-adjoint-grad` tratam uma perda avaliada apenas no ponto final. Regularizadores como a energia cinética $\int_0^T\|\mathbf{f}(\mathbf{x}(t),\boldsymbol\theta,t)\|^2\,dt$ de :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` acumulam um custo ao longo da trajetória. Seja

   $$
   \mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol\theta, t)\,dt .
   $$

    1. Estenda a demonstração variacional da :eqref:`eq_mdl-ode-adjoint` para mostrar que o adjunto adquire um termo de fonte, $\dot{\mathbf{a}} = -(\partial\mathbf{f}/\partial\mathbf{x})^\top\mathbf{a} - \nabla_{\mathbf{x}}\ell$ com $\mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$, e que $\partial\mathcal{L}/\partial\boldsymbol\theta = \int_0^T \big((\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a} + \nabla_{\boldsymbol\theta}\ell\big)\,dt$.
    1. :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` preferem acrescentar ao estado uma coordenada $E$ com $\dot{E} = \ell$ e $E(0) = 0$, somando $E(T)$ à perda terminal. Aplique a :eqref:`eq_mdl-ode-adjoint` ao estado estendido $(\mathbf{x},E)$ e mostre que ela reproduz exatamente o item (a).
    1. Para a energia cinética, $\ell = \|\mathbf{f}\|^2$. Escreva $\nabla_{\mathbf{x}}\ell$ como um produto vetor–jacobiana. Quantas passagens em modo reverso por $\mathbf{f}$ um passo da EDO adjunta passa a exigir?
   :exlabel:`ex_mdl-odes-solvers-running-loss-adjoint`

<!--en:7e8e8432-->
1. [code] **Reconstruindo a trajetória de trás para a frente.** ● O adjunto contínuo pode evitar o armazenamento dos estados diretos integrando $\mathbf{x}(t)$ para trás a partir de $\mathbf{x}(T)$ junto com $\mathbf{a}(t)$. A :numref:`sec_mdl-adjoint-method` mostrou que um modo que decai à taxa $\lambda$ amplifica um erro $\delta$ no estado armazenado $\mathbf{x}(T)$ para $e^{\lambda T}\delta$.
    1. Sejam $\mathbf R$ a rotação por $0.6$ radianos e $\mathbf C=\mathbf R\,\mathrm{diag}(-50,-1)\,\mathbf R^\top$. Integre $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ de $(1,1)$ até o instante $T$ com $2000$ passos de RK4 (`solve` com `rk4_step`) e, em seguida, integre para trás a partir do resultado pelo mesmo intervalo, usando horizonte negativo. Reporte o erro de reconstrução para $T=0.25$, $0.5$, $1$ e $2$, comparando seu crescimento com $e^{50T}\delta$. Qual valor de $\delta$ se ajusta aos dados? Por que ele fica mais próximo de $10^{-17}$ do que do $10^{-16}$ usado no texto? *Dica: qual é a magnitude das coordenadas de $\mathbf{x}(T)$?*
    1. Repita com a própria matriz $\mathrm{diag}(-50,-1)$. De $T=0.5$ em diante, ela reconstrói a partida com precisão muito superior à de $\mathbf C$. Por quê?
    1. O checkpointing de ativações (:numref:`subsec_activation_checkpointing`) armazena o estado no início de cada segmento da trajetória. Um esquema híbrido reconstrói os estados internos de um segmento integrando para trás a partir do checkpoint ao final dele. Para a matriz $\mathbf C$ do item (a), qual é a maior duração de segmento para a qual a deriva $e^{50T}\delta$ com $\delta=10^{-16}$ permanece abaixo de $10^{-8}$?
   :exlabel:`ex_mdl-odes-solvers-backward-reconstruction`

<!--en:d7fbb18e-->
1. **Log-determinante de um passo residual.** ●● A mudança instantânea de variáveis da :eqref:`eq_mdl-ode-instant-cov` é um limite de passos infinitesimais. Um passo residual finito $F(\mathbf{x})=\mathbf{x}+\mathbf{g}(\mathbf{x})$ requer seu log-determinante exato, como nas redes residuais invertíveis de :citet:`Behrmann.Grathwohl.Chen.ea.2019`.
    1. Seja $\mathbf{g}$ lipschitziana com constante $c<1$. Em $d=1$, o argumento de uma linha da :numref:`subsec_mdl-flow-order` (um passo de Euler é crescente quando $hL<1$) mostra que $F$ é estritamente crescente e, portanto, injetora. Para $d$ geral, reescreva $F(\mathbf{x})=\mathbf{y}$ como uma equação de ponto fixo para $\mathbf{x}$ e use o teorema do ponto fixo de Banach, tal como na demonstração de Picard–Lindelöf, para mostrar que $F$ é uma bijeção de $\mathbb{R}^d$. Com que velocidade converge a iteração de ponto fixo?
    1. Mostre que $\|\mathbf J_{\mathbf{g}}\|\le c$, em que $\mathbf J_{\mathbf{g}}$ é a jacobiana de $\mathbf{g}$, e use os autovalores de $\mathbf J_{\mathbf{g}}$ para demonstrar que

       $$
       \log\det(\mathbf{I} + \mathbf J_{\mathbf{g}})
       = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\big(\mathbf J_{\mathbf{g}}^k\big).
       $$

    1. Um passo de Euler tem $\mathbf{g}=h\mathbf{f}$ e $\mathbf J_{\mathbf{g}}=h\mathbf J$. Compare $\log\det(\mathbf{I}+h\mathbf J)$ com o termo $h\operatorname{tr}\mathbf J$ acumulado por passo na :eqref:`eq_mdl-ode-cnf-likelihood`. Qual é a ordem da diferença por passo, e qual é a ordem total ao longo de $T/h$ passos?
    1. O estimador de Hutchinson da :eqref:`eq_mdl-ode-hutchinson` estima $\operatorname{tr}(\mathbf J_{\mathbf{g}}^k)$ por $\boldsymbol{\epsilon}^\top \mathbf J_{\mathbf{g}}^k\boldsymbol{\epsilon}$. Quantos produtos vetor–jacobiana por sonda custa a série truncada após $K$ termos?
   :exlabel:`ex_mdl-odes-solvers-residual-logdet`

<!--en:ffb74c1c-->
1. [code] **Variância do estimador de Hutchinson.** ● O estimador da :eqref:`eq_mdl-ode-hutchinson` estima $\operatorname{tr}\mathbf M$ por $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ para uma única sonda $\boldsymbol{\epsilon}$. Seja $\mathbf S=(\mathbf M+\mathbf M^\top)/2$, de modo que $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}=\boldsymbol{\epsilon}^\top \mathbf S\boldsymbol{\epsilon}$.
    1. Mostre que a variância de $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ vale $2\|\mathbf S\|_F^2$ para sondas gaussianas e $2\sum_{i\neq j}S_{ij}^2$ para sondas de Rademacher. Para quais matrizes uma única sonda de Rademacher é exata?
    1. Monte explicitamente a jacobiana $\mathbf J=\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$ do campo com tração linear, usando os pesos e o ponto do experimento de Hutchinson (uma matriz $50\times50$). Avalie ambas as variâncias e compare suas raízes quadradas com os dois desvios padrão por sonda única impressos pelo experimento. De quantas sondas cada distribuição precisa para atingir erro padrão de $0.01$?
    1. Em um CNF, $\mathbf M$ é a jacobiana $\partial\mathbf{f}/\partial\mathbf{x}$ em dimensão $d$. Suponha que todos os elementos tenham magnitude comparável. Como escala com $d$ o erro padrão relativo $\sqrt{\textrm{Var}}/|\operatorname{tr}\mathbf M|$ de uma única sonda quando os elementos da diagonal compartilham o mesmo sinal, e quando seus sinais são aleatórios?
    1. No treinamento, cada um dos $B$ pontos de um minilote possui sua própria trajetória e sua própria sonda fixa. Como o ruído da log-verossimilhança média depende de $B$? Para qual valor de $B$ ele iguala o ruído obtido para um único ponto com sondas novas em $N=100$ passos?
   :exlabel:`ex_mdl-odes-solvers-hutchinson-variance`

<!--en:f0af9483-->
1. [code] **Adjuntos discreto e contínuo.** ●● Retropropagar através de um solucionador diferencia o programa executado, ao passo que aplicar um solucionador à EDO adjunta da :eqref:`eq_mdl-ode-adjoint` aproxima o gradiente do fluxo exato :cite:`Kidger.2022`. Compare as duas recursões passo a passo para um campo autônomo com jacobiana $\mathbf J(\mathbf{x})=\partial\mathbf{f}/\partial\mathbf{x}$ e estados diretos $\mathbf{x}_n$.
    1. Para o Euler explícito, o adjunto discreto da :eqref:`eq_mdl-ode-discrete-adjoint` calcula $\mathbf{a}_n=(\mathbf{I}+h\mathbf J(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$, enquanto um passo explícito de Euler da EDO adjunta indo de $t_{n+1}$ para $t_n$ calcula $\mathbf{a}_n=\mathbf{a}_{n+1}+h\mathbf J(\mathbf{x}_{n+1})^\top\mathbf{a}_{n+1}$. Delimite a diferença entre as duas atualizações para $\mathbf{f}$ suave. Em um campo linear, as duas coincidem, e o texto afirmou que a diferença até o gradiente do fluxo contínuo passa a ser o próprio erro de Euler; torne isso preciso para o programa escalar $x_N=(1+h\theta)^Nx_0$, mostrando que a recursão calcula o gradiente $T\,x_N^2/(1+h\theta)$ encontrado no texto e que ele vale $T\,x(T)^2\big(1-h\theta(1+\theta T)\big)+O(h^2)$.
    1. Diferencie um passo de Heun $\mathbf{x}_{n+1}=\mathbf{x}_n+\tfrac{h}{2}\big[\mathbf{f}(\mathbf{x}_n)+\mathbf{f}(\mathbf{u}_n)\big]$, com $\mathbf{u}_n=\mathbf{x}_n+h\mathbf{f}(\mathbf{x}_n)$, para obter sua recursão de adjunto discreto. Mostre que essa recursão coincide com um passo de Heun da EDO adjunta de $t_{n+1}$ para $t_n$ no qual $\mathbf J(\mathbf{x}_{n+1})$ é substituída por $\mathbf J(\mathbf{u}_n)$. Em que ordem em $h$ diferem as duas atualizações?
    1. Para um campo linear $\mathbf{f}(\mathbf{x})=\mathbf A\mathbf{x}$, um passo de RK4 multiplica o estado por $R(h\mathbf A)$, em que $R(z)=1+z+z^2/2+z^3/6+z^4/24$ é a função de estabilidade do RK4 (:numref:`sec_mdl-euler-runge-kutta`; o Exercício :exref:`ex_mdl-odes-solvers-rotating-modes` de lá a estuda sobre o eixo imaginário). Mostre que o adjunto discreto do RK4 coincide com um passo de RK4 da EDO adjunta.
    1. Substitua o passo de Euler de `loss_and_grad_unrolled` por um passo de RK4 e calcule o gradiente da perda desenrolada por diferenças finitas centrais em vez de uma varredura reversa manual. Meça sua distância até o gradiente do adjunto contínuo `g_cont` para $N=5$, $10$, $20$, $40$ e $80$ passos. A regra do trapézio que calcula `g_cont` usa `n_quad = 2000` intervalos e tem precisão de apenas cerca de $10^{-7}$, por isso refine-a antes. Qual inclinação você mede? Qual ordem herda o gradiente calculado através de um solucionador de ordem $p$?
   :exlabel:`ex_mdl-odes-solvers-re-derive-adjoint-equations`

<!--en:cd6fda23-->
1. [code] **Fórmula de Liouville.** ●● A mudança instantânea de variáveis acompanhou uma densidade ao longo de uma trajetória. Este exercício a demonstra por uma segunda via, através da própria jacobiana $\mathbf M(t)=D\Phi_t(\mathbf{x}_0)$ do mapa de fluxo.
    1. Diferencie $\tfrac{d}{dt}\Phi_t(\mathbf{x}_0)=\mathbf{f}(\Phi_t(\mathbf{x}_0),t)$ em relação a $\mathbf{x}_0$ para obter a equação variacional $\dot{\mathbf M}=\mathbf J(\mathbf{x}(t),t)\,\mathbf M$ com $\mathbf M(0)=\mathbf{I}$.
    1. Demonstre a fórmula de Jacobi $\tfrac{d}{dt}\det \mathbf M=\operatorname{tr}(\mathbf M^{-1}\dot{\mathbf M})\det \mathbf M$ para $\mathbf M(t)$ invertível. *Dica: escreva $\det \mathbf M(t+h)=\det \mathbf M(t)\,\det\big(\mathbf{I}+h\mathbf M^{-1}\dot{\mathbf M}+O(h^2)\big)$ e use o Lema.*
    1. Conclua que $\log|\det D\Phi_T(\mathbf{x}_0)|=\int_0^T\operatorname{tr}\mathbf J(\mathbf{x}(t),t)\,dt$, e deduza a :eqref:`eq_mdl-ode-cnf-likelihood` a partir da mudança discreta de variáveis da :eqref:`eq_mdl-ode-discrete-cov` aplicada à bijeção $\Phi_T$. Para um campo linear, o resultado reduz-se à fórmula da :eqref:`eq_mdl-ode-jacobi`.
    1. Integre $\dot{\mathbf M}=\mathbf J\mathbf M$ com RK4 ao lado do campo tanh de $8$ unidades da :numref:`sec_mdl-continuous-normalizing-flows`, na célula que verifica a integral do traço (antes que o experimento de Hutchinson reutilize os nomes de seus pesos), e compare $\log|\det \mathbf M(1)|$ com a integral do traço e com o log-determinante impressos por aquela célula.
   :exlabel:`ex_mdl-neural-odes-liouville`

<!--en:d7268f3f-->
[Discussões](https://d2l.discourse.group/t/36868)

<!--en:089815a4-->
EDOs Neurais, Sensibilidade Adjunta e Fluxos Contínuos<br>**ResNets de profundidade contínua · EDO adjunta de Pontryagin · regra do traço de Liouville · FFJORD de Hutchinson**

<!--en:7b8ccb28-->
::: {.slide title="Por Que Fluxos Normalizadores Discretos Esbarram em O(d³)"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:c0c27b4b-->
Treinar uma camada discreta invertível $\mathbf{g} : \mathbb{R}^d \to \mathbb{R}^d$ por máxima verossimilhança exige o determinante da jacobiana:

<!--en:adfa5c5d-->
- **A barreira $O(d^3)$ do determinante:** para uma imagem RGB $32 \times 32$ ($d = 3072$), calcular $\det\mathbf{J}_{\mathbf{g}}$ custa $\approx 2 \times 10^{10}$ FLOPs/camada, forçando arquiteturas triangulares ou de acoplamento.

<!--en:110c1108-->
- **Saída em tempo contínuo:** substituir camadas discretas por $\dot{\mathbf{x}} = \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ converte $\log|\det\mathbf{J}|$ na integral do **traço** $-\int_0^T \operatorname{tr}(\mathbf{J})\,dt$, estimada de forma não viesada em 1 VJP.

<!--en:8aae0207-->
::: {.slide title="Redes Residuais como Discretizações de Euler Explícito"}

<!--en:9d2ab3cf-->
[De ResNets a EDOs]{.kicker}

<!--en:e1dec338-->
Colocar um bloco residual ao lado de um passo de Euler explícito de uma EDO revela que uma ResNet é um sistema dinâmico discretizado com tamanho de passo unitário $h = 1$:

<!--en:5ab5a57a-->
- **Bloco residual discreto ($l = 0, \ldots, L-1$):**
  $$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}_{\boldsymbol{\theta}_l}(\mathbf{x}_l)$$

<!--en:e82272b9-->
- **Passo de Euler explícito ($t_n = nh$):**
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n, t_n)$$

<!--en:d697a073-->
- **Diferença qualitativa entre passos e fluxos:** em $\dot{x} = -x$, o fluxo exato $\Phi_t(x) = e^{-t}x$ é uma bijeção suave para todo $t \in \mathbb{R}$, enquanto um único passo de Euler com $h = 1$ leva $x \mapsto x - x = 0$, colapsando todo $\mathbb{R}$ na origem.

<!--en:a6b72098-->
::: {.slide title="O Limite da EDO Neural: Quatro Ganhos e Quatro Ressalvas"}

<!--en:e87e59a5-->
[O Modelo Contínuo]{.kicker}

<!--en:14312d2d-->
Tomar o limite contínuo $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ troca quatro ganhos teóricos por quatro ressalvas práticas:

<!--en:a30a93f2-->
- **1. Fluxo bijetor $\Phi_T$** $\leftrightarrow$ trajetórias sem cruzamentos preservam a ordem em 1D.

<!--en:dd33f6ba-->
- **2. Solucionador adaptativo na inferência** $\leftrightarrow$ treinamento grosseiro com Euler ajusta um programa discreto.

<!--en:7418d847-->
- **3. EDO adjunta com memória $O(1)$** $\leftrightarrow$ reintegrar o estado para trás amplifica arredondamentos por $e^{\lambda T}$.

<!--en:decef7ec-->
- **4. Verossimilhança via traço $-\operatorname{tr}(\mathbf{J})$** $\leftrightarrow$ sondas de Hutchinson introduzem variância de Monte Carlo.

<!--en:1109e72b-->
::: {.slide title="Ressalva 1: Fluxos Contínuos na Reta Preservam a Ordem"}

<!--en:00351b3f-->
[Expressividade Topológica]{.kicker}

<!--en:795a5d87-->
Como trajetórias de uma EDO lipschitziana não podem se cruzar no espaço-tempo, uma EDO neural 1D é estritamente menos expressiva do que um bloco residual de 1 passo:

<!--en:c6a0cba0-->
- **Monotonicidade estrita em $\mathbb{R}$:** se $x < y$, suas trajetórias sob $\dot{z} = f(z, t)$ nunca podem se encontrar (pela unicidade de Picard–Lindelöf aplicada para trás a partir de qualquer cruzamento), logo $\Phi_T(x) < \Phi_T(y)$ para todo $T > 0$.

<!--en:9ddf84aa-->
- **Por que a reflexão $x \mapsto -x$ falha em 1D:** trocar $-1$ e $+1$ inverte a ordem. Um passo residual discreto $x + f(x)$ com $f(x) = -2x$ realiza $x \mapsto -x$ porque $hL = 2 > 1$ salta por cima do cruzamento.

<!--en:48e010a7-->
- **Solução por aumento de dimensão 2D:** imergir $x \mapsto (x, 0) \in \mathbb{R}^2$ e girar por $\dot{\mathbf{x}} = \pi\mathbf{K}\mathbf{x}$ fornece $\Phi_1 = e^{\pi\mathbf{K}} = -\mathbf{I}$, levando $(x, 0) \to (-x, 0)$ por semicírculos sem cruzamento.

<!--en:4505c23d-->
::: {.slide title="Discretizar e Depois Otimizar: Treinando pelo Solucionador"}

<!--en:aec61804-->
[Configuração de Treinamento]{.kicker}

<!--en:31dc0fee-->
Para mapear $64$ pontos do círculo unitário em uma elipse centrada em $(1.5, 0)$ com semieixos $(1.2, 0.4)$, treinamos uma rede `tanh` de 32 unidades retropropagando diretamente através de $N = 10$ passos desenrolados ($h = 0.1$) de **Euler** ou **RK4**:

<!--en:87472d31-->
Avaliadas no objetivo de 10 passos em que foram treinadas, ambas as execuções reduzem o MSE nos pontos finais de $O(1)$ para menos de $10^{-5}$.

<!--en:365e1832-->
::: {.slide title="Ressalva 2: Aprendemos um Fluxo Contínuo ou um Programa?"}

<!--en:50dded7f-->
[Refinamento na Inferência]{.kicker}

<!--en:6069aa9b-->
O que acontece ao avaliar os campos vetoriais treinados com mais passos ($N = 100$ e $N = 1000$, mantendo $Nh = 1$) para aproximar seus fluxos contínuos em tempo 1, ou ao testar a invertibilidade em viagem de ida e volta?

<!--en:8f14f44b-->
- **Euler treinou um programa de 10 passos:** refinar o passo torna a rede treinada com Euler *pior* (o erro salta de $9 \times 10^{-4}$ para $2 \times 10^{-2}$), porque seus pesos compensavam o erro grosseiro de truncamento em $h = 0.1$.

<!--en:801b1b5b-->
- **RK4 treinou um fluxo verdadeiro:** como 10 passos de RK4 já eram exatos na precisão de trabalho, seu erro final permanece no mesmo patamar (cerca de $10^{-3}$) para todos os $N \in \{10, 100, 1000\}$.

<!--en:58243b4e-->
- **Erro discreto de ida e volta:** executar $N$ passos diretos de Euler seguidos de $N$ passos reversos de Euler erra $\mathbf{x}_0$ por $O(h) = O(1/N)$ ($5.5 \times 10^{-2} \to 5.5 \times 10^{-4}$).

<!--en:0d3a0d4e-->
::: {.slide title="Três Paradigmas para Treinar Campos Vetoriais Contínuos"}

<!--en:1498b5e7-->
[Contrapartidas Computacionais]{.kicker}

<!--en:b9133b2a-->
- **Euler explícito desenrolado ($N = 10$):** custa $10$ avaliações diretas $+ 10$ reversas e memória $O(N)$, mas ajusta a discretização grosseira de 10 passos (refinar $N$ na inferência aumenta o erro).

<!--en:fbecd518-->
- **RK4 clássico desenrolado ($N = 10$):** custa $40$ avaliações diretas $+ 40$ reversas, reproduzindo o fluxo contínuo verdadeiro até $O(h^4)$ em qualquer solucionador de inferência.

<!--en:3732bd81-->
- **Score e flow matching (§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}):** faz regressão direta sobre alvos em forma fechada com **1 avaliação direta + 1 reversa** e memória $O(1)$, sem solucionador de EDO no laço de treinamento.

<!--en:1240b7f9-->
::: {.slide title="Retropropagação Contínua: O Estado Adjunto a(t)"}

<!--en:7136f201-->
[O Método Adjunto]{.kicker}

<!--en:5ef57e8d-->
Em uma rede discreta, a diferenciação automática em modo reverso propaga a sensibilidade $\mathbf{a}_l = \frac{\partial\mathcal{L}}{\partial\mathbf{x}_l}$ para trás da camada $l+1$ até a camada $l$. Em tempo contínuo, acompanhamos o **estado adjunto** em cada instante $t \in [0, T]$:

<!--en:4c731ce5-->
- **Caso escalar resolvido ($\dot{x} = \theta x$, $x(0) = x_0$, $\mathcal{L} = \frac{1}{2}x(T)^2$):**
  - **Diferenciação direta:** como $x(T) = e^{\theta T}x_0$, temos $\frac{\partial\mathcal{L}}{\partial\theta} = x(T)\frac{\partial x(T)}{\partial\theta} = T\,x(T)^2$ ($= e^2 \approx 7.389$ para $\theta = T = x_0 = 1$).
  - **Perspectiva adjunta:** uma perturbação $\delta x(t)$ no instante $t$ é amplificada pelo fluxo restante $e^{\theta(T-t)}$ até o instante $T$; logo, $a(t) = e^{\theta(T-t)}x(T)$, que satisfaz a EDO reversa $\dot{a}(t) = -\theta a(t)$.

<!--en:23fef549-->
::: {.slide title="Geometria do Adjunto Escalar: Produto Constante a(t)x(t)"}

<!--en:dcd3b746-->
[Geometria Adjunta]{.kicker}

<!--en:f47ab2d5-->
Uma perturbação paramétrica $\delta\theta$ altera a velocidade no instante $t$ em $\frac{\partial f}{\partial\theta}\delta\theta = x(t)\delta\theta$, e o adjunto $a(t)$ converte esse impulso em seu impacto final sobre $\mathcal{L}$:

<!--en:e18ecb4d-->
- **Crescimento direto do estado:** $x(t) = e^{\theta t}x_0$ cresce exponencialmente de $t = 0$ até $T$.

<!--en:9ae4bb02-->
- **Decaimento do adjunto:** $a(t) = e^{\theta(T-t)}x(T)$ cresce de $T$ até $0$ (encolhendo quando lido da esquerda para a direita).

<!--en:58c0ff51-->
- **Cancelamento exato no produto:**
  $$\frac{\partial\mathcal{L}}{\partial\theta} = \int_0^T a(t)\,\frac{\partial f}{\partial\theta}(x(t), \theta)\,dt = \int_0^T x(T)^2\,dt = T\,x(T)^2$$

<!--en:c5422a85-->
::: {.slide title="Equações Adjuntas Contínuas de Pontryagin"}

<!--en:d0c01ef8-->
[Teorema Geral]{.kicker}

<!--en:0ba99427-->
Para $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ e perda terminal $\mathcal{L} = \ell(\mathbf{x}(T))$, o adjunto $\mathbf{a}(t) = \frac{\partial\mathcal{L}}{\partial\mathbf{x}(t)}$ e o gradiente em relação aos parâmetros são integrados para trás no tempo a partir de $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$:

<!--en:64fb8d88-->
- **Um VJP por passo:** ambos os produtos são produtos vetor–jacobiana padrão em modo reverso semeados com $\mathbf{a}(t)$, sem jamais montar a jacobiana $d \times d$.

<!--en:120cf72e-->
::: {.slide title="Demonstração Variacional das Equações Adjuntas Contínuas"}

<!--en:5d5ccc2a-->
[Dedução]{.kicker}

<!--en:ae603824-->
Por que aparecem o sinal negativo e a jacobiana transposta $-(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top$ na EDO adjunta reversa?

<!--en:ab6a3122-->
1. **Linearize uma perturbação nos parâmetros ($\delta\boldsymbol{\theta}$):** diferenciar $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ mostra como a perturbação da trajetória $\delta\mathbf{x}(t)$ evolui a partir de $\delta\mathbf{x}(0) = \mathbf{0}$:
   $$\delta\dot{\mathbf{x}}(t) = \frac{\partial\mathbf{f}}{\partial\mathbf{x}}\,\delta\mathbf{x}(t) + \frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,\delta\boldsymbol{\theta}$$

<!--en:001f8da6-->
2. **Diferencie o produto interno $\mathbf{a}(t)^\top\delta\mathbf{x}(t)$:** pela regra do produto, escolher $\dot{\mathbf{a}} = -(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top\mathbf{a}$ faz os termos acoplados ao estado se cancelarem identicamente:
   $$\frac{d}{dt}\left(\mathbf{a}^\top\delta\mathbf{x}\right) = \dot{\mathbf{a}}^\top\delta\mathbf{x} + \mathbf{a}^\top\delta\dot{\mathbf{x}} = -\mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta} = \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta}$$

<!--en:642205c9-->
3. **Integre de $0$ até $T$:** usar $\delta\mathbf{x}(0) = \mathbf{0}$ e $\mathbf{a}(T)^\top\delta\mathbf{x}(T) = \delta\mathcal{L}$ produz $\delta\mathcal{L} = \left(\int_0^T \mathbf{a}(t)^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,dt\right)\delta\boldsymbol{\theta}$.

<!--en:dd12bc7a-->
::: {.slide title="Discretizar e Depois Otimizar vs. Otimizar e Depois Discretizar"}

<!--en:e06cfaa8-->
[Adjunto Discreto vs. Contínuo]{.kicker}

<!--en:d4585228-->
- **Discretizar e depois otimizar (retropropagação):** diferencia exatamente o programa de Euler de $N$ passos via $\mathbf{a}_n = (\mathbf{I} + h\mathbf{J}(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$ (com um checkpoint a cada $\sqrt{N}$ passos, mantendo cerca de $2\sqrt{N}$ estados).

<!--en:3ab86c91-->
- **Otimizar e depois discretizar (adjunto contínuo):** integra $\dot{\mathbf{a}} = -\mathbf{J}^\top\mathbf{a}$ para trás; se $\mathbf{x}(t)$ for reintegrado para trás sem checkpoints, um modo contrativo $\lambda = 50$ amplifica o arredondamento em `fp64` por $e^{50T} \approx 5 \times 10^{21}$.

<!--en:42592fb6-->
::: {.slide title="Medindo Adjuntos Discreto vs. Contínuo em 2D"}

<!--en:1b718c47-->
[Verificação Numérica]{.kicker}

<!--en:07cedd21-->
Na espiral plana $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ com perda $\mathcal{L} = \frac{1}{2}\|\mathbf{x}(T)\|^2$ em $T = 2$, a integral do adjunto contínuo vale $\frac{\partial\mathcal{L}}{\partial\mathbf{A}} = \int_0^T \mathbf{a}(t)\mathbf{x}(t)^\top\,dt$:

<!--en:d7204d29-->
::: {.slide title="Ressalva 3: Integrar para Trás Amplifica Erros por e^(λT)"}

<!--en:0b618086-->
[Memória vs. Deriva Numérica]{.kicker}

<!--en:29a0a0e2-->
Avaliar a jacobiana $\mathbf{J}(\mathbf{x}(t))$ durante a passagem adjunta reversa requer os estados diretos $\mathbf{x}(t)$. O que dá errado se descartarmos a fita direta e reintegrarmos $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$ para trás a partir de $\mathbf{x}(T)$ em memória $O(1)$?

<!--en:cd8dfc72-->
- **Contrativo na ida = explosivo na volta:** um modo estável na ida $\dot{x} = -\lambda x$ ($\lambda > 0$) transforma-se em um modo instável $\dot{x} = +\lambda x$ quando integrado de $T$ até $0$.

<!--en:91ce63f4-->
- **Amplificação catastrófica do arredondamento em Float64:** em um modo rígido $\lambda = 50$, o arredondamento em `float64` de magnitude $\delta \approx 10^{-16}$ no estado final armazenado $\mathbf{x}(T)$ cresce para $e^{50T}\delta$:
  - Em $T = 0.25$: a deriva é $e^{12.5} \cdot 10^{-16} \approx 2.7 \times 10^{-11}$.
  - Em $T = 1.00$: a deriva é $e^{50} \cdot 10^{-16} \approx 5 \times 10^{5}$ (destruindo por completo a trajetória e o gradiente).

<!--en:97aa55fa-->
**Boa prática de sistemas:** use **discretizar e depois otimizar** (retropropagação pelo solucionador) com **checkpointing de ativações** a cada $\sqrt{N}$ passos, armazenando apenas $2\sqrt{N} \approx 63$ estados para $N = 1000$ e recalculando os trechos *para a frente* no tempo, de modo que nenhum modo seja integrado contra sua direção estável.

<!--en:59a580f8-->
::: {.slide title="Equação de Liouville: Mudança Instantânea de Variáveis"}

<!--en:f63dcac2-->
[Fluxos Normalizadores Contínuos]{.kicker}

<!--en:f51b625b-->
Em um passo curto $h$, a jacobiana do fluxo $\mathbf{I} + h\mathbf{J} + o(h)$ satisfaz $\det(\mathbf{I} + h\mathbf{J}) = 1 + h\operatorname{tr}(\mathbf{J}) + O(h^2)$. Fazer $h \to 0$ fornece a **regra do traço de Liouville**:

<!--en:a28eef25-->
- **Zero determinantes $O(d^3)$:** integra a log-densidade ao longo da trajetória usando apenas o traço de primeira ordem.

<!--en:e530ae49-->
::: {.slide title="Divergente como Contração de Volume e Variação de Densidade"}

<!--en:9914b045-->
[Intuição Geométrica]{.kicker}

<!--en:fffe81dd-->
Integrar $-\operatorname{tr}(\mathbf{J})$ de $0$ até $T$ substitui a soma de log-determinantes $O(d^3)$ por camada por uma única integral de linha:

<!--en:277c5376-->
- **Caso especial linear (fórmula de Jacobi):** para $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$, vale $\det(e^{\mathbf{A}t}) = e^{t\operatorname{tr}\mathbf{A}}$. Na espiral contrativa ($\operatorname{tr}\mathbf{A} = -0.5 - 0.5 = -1$), a área do disco encolhe por $e^{-1.2} \approx 0.30$ em $t = 1.2$, enquanto a densidade ao longo de cada trajetória sobe por $e^{+1.2} \approx 3.32$.

<!--en:c98c53ce-->
::: {.slide title="Verificando a Integral do Traço em um Fluxo Não Linear"}

<!--en:1b718c47-2-->
[Verificação Numérica]{.kicker}

<!--en:3915a277-->
Em um campo vetorial não linear de 8 unidades `tanh`, $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1)$, o divergente $\operatorname{tr}\mathbf{J}(\mathbf{x})$ varia continuamente ao longo da trajetória, mas sua integral temporal por RK4 coincide com o log-determinante por diferenças finitas $\log|\det D\Phi_1(\mathbf{x}_0)|$ em 8 dígitos:

<!--en:178fed37-->
::: {.slide title="O Estimador de Traço de Hutchinson e o FFJORD"}

<!--en:892c09d3-->
[Estimação Estocástica do Traço]{.kicker}

<!--en:b3110c1f-->
Para qualquer sonda isotrópica $\boldsymbol{\epsilon}$ com $\mathbb{E}[\boldsymbol{\epsilon}\boldsymbol{\epsilon}^\top] = \mathbf{I}$, o **estimador de Hutchinson** calcula $\operatorname{tr}(\mathbf{J})$ em **um único** VJP em modo reverso:

<!--en:29a8ec71-->
- **Rademacher ($\epsilon_i \in \{\pm 1\}$) supera gaussiana:** como $\epsilon_i^2 \equiv 1$ deterministicamente, sondas de Rademacher têm **variância diagonal nula** ($2\sum_{i \neq j} S_{ij}^2$ vs. $2\sum_{i,j} S_{ij}^2$ na gaussiana).

<!--en:e45d9dfc-->
::: {.slide title="Comparando Sondas de Rademacher vs. Gaussianas em d = 50"}

<!--en:6326b828-->
[Variância do Estimador]{.kicker}

<!--en:65c12617-->
Em $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) - \mathbf{x}$ em $d = 50$ dimensões, a tração $-\mathbf{x}$ contribui com $-1$ em cada elemento diagonal $J_{ii}$ ($\operatorname{tr}\mathbf{J} \approx -50$). Como $\boldsymbol{\epsilon}^\top\boldsymbol{\epsilon} = d = 50$ deterministicamente para sondas de Rademacher, elas evitam a penalidade de variância diagonal $2\sum_i J_{ii}^2 \approx 100$ das sondas gaussianas:

<!--en:ff1dd51c-->
::: {.slide title="Ressalva 4: Sondas Fixas vs. Sondas Novas na Trajetória"}

<!--en:49ab8b88-->
[Contrapartida de Projeto do FFJORD]{.kicker}

<!--en:126e6c22-->
Ao integrar $\int_0^T \boldsymbol{\epsilon}^\top\mathbf{J}(\mathbf{x}(t))\boldsymbol{\epsilon}\,dt$ ao longo de $N$ passos do solucionador, devemos manter uma única sonda $\boldsymbol{\epsilon}$ fixa por toda a trajetória ou sortear uma nova $\boldsymbol{\epsilon}_n$ a cada passo?

<!--en:94dfc910-->
- **Sondas novas ($\text{SD} \propto 1/\sqrt{N}$):** os erros independentes por passo se cancelam na média (o desvio padrão cai de $1.7$ em $N=10$ para $0.17$ em $N=1000$), mas injetam ruído branco no lado direito da EDO, quebrando controladores adaptativos de passo.

<!--en:70f3774d-->
- **Sonda fixa (padrão do FFJORD):** manter $\boldsymbol{\epsilon}$ fixa preserva a EDO aumentada determinística e suave para RK45 e retropropagação adjunta, enquanto o SGD em minilote dilui a variância $O(1)$ das sondas entre exemplos e iterações.

<!--en:30c238e5-->
::: {.slide title="Blocos Residuais Invertíveis vs. Fluxos Contínuos"}

<!--en:d2e8dcc7-->
[Séries Discretas de Contração]{.kicker}

<!--en:c32ff1ee-->
E se mantivermos passos residuais discretos $F(\mathbf{x}) = \mathbf{x} + \mathbf{g}(\mathbf{x})$ em vez de tomar o limite contínuo $h \to 0$?

<!--en:8a783be6-->
- **Invertibilidade por contração de Banach ($c < 1$):** se $\mathbf{g}$ tem constante de Lipschitz $c = \|\mathbf{J}_{\mathbf{g}}\|_2 < 1$ (normalização espectral), então $\mathbf{x} = \mathbf{y} - \mathbf{g}(\mathbf{x})$ é uma contração, tornando $F$ uma bijeção global cuja inversa é calculada por iteração de ponto fixo com taxa geométrica $c^k$.

<!--en:f9e34fbb-->
- **Log-determinante em série de potências (i-ResNet):** quando $\|\mathbf{J}_{\mathbf{g}}\|_2 \le c < 1$, expandir $\log(1 + \lambda_i)$ nos autovalores de $\mathbf{J}_{\mathbf{g}}$ expressa o log-determinante discreto como uma série infinita de traços:
  $$\log\det(\mathbf{I} + \mathbf{J}_{\mathbf{g}}) = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\!\left(\mathbf{J}_{\mathbf{g}}^k\right)$$

<!--en:87249839-->
- **Por que fluxos contínuos vencem:** uma ResNet invertível discreta precisa impor $\|\mathbf{J}_{\mathbf{g}}\|_2 < 1$ e pagar $K$ VJPs sequenciais por camada para truncar a série de potências, enquanto um fluxo normalizador contínuo precisa **apenas do termo linear $k = 1$ do traço** $h\operatorname{tr}(\mathbf{J})$, sem teto sobre a constante de Lipschitz.

<!--en:a0363035-->
::: {.slide title="Adjuntos com Custo Integrado e Regularização Cinética"}

<!--en:9ec76c86-->
[Estendendo a EDO Adjunta]{.kicker}

<!--en:54cd0d73-->
Na prática, fluxos normalizadores contínuos frequentemente acrescentam à perda terminal $\ell_T(\mathbf{x}(T))$ uma penalidade integral ao longo do percurso, $\mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol{\theta}, t)\,dt$, incentivando trajetórias retas e não rígidas:

<!--en:e453a38a-->
- **EDO adjunta com termo de fonte contínuo:** estender a demonstração variacional acrescenta $-\nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t)$ como fonte contínua que injeta sensibilidade durante a passagem reversa:
  $$\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^{\!\top}\mathbf{a}(t) - \nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t), \qquad \mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$$

<!--en:c16d833e-->
- **Energia cinética e regularização de Frobenius da jacobiana (RNODE):** penalizar $\ell(\mathbf{x}, \boldsymbol{\theta}, t) = \|\mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)\|^2 + \lambda\|\mathbf{J}(\mathbf{x}, t)\|_F^2$ evita trajetórias curvas e rígidas, reduzindo em ordens de grandeza as avaliações de solucionadores adaptativos.

<!--en:2bf2e644-->
::: {.slide title="Teste de Conceitos: Expressividade, Adjuntos e Densidades"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:5301bcce-->
Teste seu domínio sobre EDOs neurais e fluxos normalizadores contínuos:

<!--en:acdd2a93-->
1. **Obstrução topológica em 1D:** por que um bloco residual de 1 camada $x \mapsto x - 3x = -2x$ consegue inverter a orientação da reta real, enquanto nenhuma EDO neural lipschitziana $\dot{x} = f(x, t)$ em $\mathbb{R}$ jamais pode mapear $(-1, 1) \mapsto (2, -2)$?

<!--en:179fb183-->
2. **Checkpointing vs. integração reversa:** em um sistema com modo de decaimento rápido $\lambda = 50$ ao longo de $T = 1$, por que o checkpointing de ativações permanece estável enquanto a reintegração reversa do estado perde todos os 16 dígitos de precisão em `float64`?

<!--en:dbfb637a-->
3. **Escolha do estimador de traço:** para uma jacobiana diagonal $\mathbf{J} = \mathrm{diag}(c_1, \ldots, c_d)$, qual é a variância de uma única sonda de Hutchinson de **Rademacher** $\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}$?

<!--en:557b98b6-->
**Respostas:**

<!--en:45690742-->
1. Em 1D, as trajetórias contínuas de $-1$ e $+1$ teriam de se cruzar em algum instante intermediário $s \in (0, T)$ para inverter a ordem, violando a unicidade de Picard–Lindelöf. Um passo discreto com $hL = 3 > 1$ salta através da origem de uma só vez.

<!--en:f71290ac-->
2. O checkpointing salva estados na ida e apenas recalcula trechos curtos **para a frente** no tempo ($e^{-50\Delta t}$ contrai erros), sem jamais integrar para trás, onde $e^{+50T} \approx 5 \times 10^{21}$ explode os erros de arredondamento.

<!--en:18858dd5-->
3. **Zero.** Para uma matriz diagonal, $S_{ij} = 0$ para todo $i \ne j$, e $\sum_i \epsilon_i^2 c_i = \sum_i (\pm 1)^2 c_i = \sum_i c_i = \operatorname{tr}(\mathbf{J})$ é exato em uma única sonda de Rademacher.

<!--en:e58b2a6d-->
::: {.slide title="Resumo: EDOs Neurais, Adjuntos e Fluxos Contínuos"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:043dda0e-->
| Componente | Equação contínua | Custo computacional e contrapartida prática |

<!--en:21023a7a-->
| **Mapa direto da EDO neural** | $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ | Mapa bijetor $\Phi_T$; requer solucionador preciso (RK4) ou regressão direta para aprender um fluxo verdadeiro |

<!--en:d446f1bf-->
| **EDO adjunta contínua** | $\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^\top\mathbf{a}(t)$, $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ | Propaga sensibilidade para trás via 1 VJP/passo; use checkpointing direto para evitar deriva $e^{\lambda T}$ |

<!--en:d0958aa9-->
| **Gradiente dos parâmetros** | $\frac{\partial\mathcal{L}}{\partial\boldsymbol{\theta}} = \int_0^T \left(\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\right)^\top\mathbf{a}(t)\,dt$ | Retropropagar por Euler é exato para o programa discreto e fica a $O(h)$ do gradiente do fluxo |

<!--en:8d2cec5d-->
| **Log-densidade instantânea** | $\frac{d}{dt}\log p_t(\mathbf{x}(t)) = -\operatorname{tr}\!\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right) = -\nabla\cdot\mathbf{f}$ | Substitui determinantes jacobianos discretos $O(d^3)$ por uma integral de linha 1D do traço |

<!--en:f671b1a5-->
| **Traço de Hutchinson (FFJORD)** | $\operatorname{tr}(\mathbf{J}) = \mathbb{E}\!\left[\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}\right]$ ($\epsilon_i \in \{\pm 1\}$) | Traço não viesado em 1 VJP por passo; sondas de Rademacher eliminam a variância diagonal |

<!--en:df8214b0-->
# Descida de Gradiente e Curvatura

<!--en:384ebabe-->
Na prática, uma taxa de aprendizado costuma ser escolhida por tentativa e erro: escolhemos um valor, acompanhamos a perda e a reduzimos caso o treinamento exploda. Como cada passo move-se no sentido oposto ao gradiente da perda, o gradiente fixa a direção e a taxa de aprendizado ajusta apenas a distância. Ainda assim, uma má escolha de distância torna o treinamento penosamente lento ou instável. Até onde podemos confiar em um passo ao longo do gradiente, e quantas iterações esse limite nos impõe?

<!--en:3cda0bea-->
Uma função de apenas duas variáveis já expõe a dificuldade. Considere a tigela elíptica $f(x, y) = \tfrac12(x^2 + 10\,y^2)$, que se curva dez vezes mais acentuadamente ao longo de $y$ do que ao longo de $x$, e comece em $(2, 1)$, onde $f = 7$ e $\nabla f = (2, 10)$. Dar um passo de tamanho $\eta$ contra o gradiente leva ao ponto $(2 - 2\eta,\, 1 - 10\eta)$. Com $\eta = 0.01$, a perda mal se move, caindo para $6.01$. Com $\eta = 0.1$, ela despenca para $1.62$. Com $\eta = 0.25$, ela *sobe* para $12.4$. Todos esses passos apontavam encosta abaixo; mudou apenas o comprimento do passo.

<!--en:ab4f8d17-->
A culpada é a curvatura. Um passo curto o bastante para manter-se seguro ao longo do eixo íngreme $y$ avança lentamente ao longo do eixo plano $x$. Mesmo a melhor taxa de aprendizado fixa precisa de $69$ iterações para reduzir o erro por um fator de $10^6$ (seis dígitos de precisão). Estique a razão de curvaturas para $1000$ — o exemplo recorrente deste capítulo, $\tfrac12(x_1^2 + 1000\,x_2^2)$ — e a descida de gradiente precisará de $6{,}908$ passos. Adicionar momento reduz essa contagem para $315$. Faremos as contas à mão na tigela mais suave, cuja hessiana $\mathrm{diag}(1, 10)$ mantém todos os números fáceis de conferir, e citaremos as contagens correspondentes para o exemplo recorrente mais rígido.

<!--en:8bf0f06f-->
Construímos a análise em três etapas. Primeiro, formalizamos a suavidade para transformar a aproximação linear local da :numref:`sec_mdl-multivariable_calculus` em uma garantia para passos finitos, produzindo o lema de descida na :eqref:`eq_mdl-opt-descent-lemma`. Em seguida, resolvemos exatamente a descida de gradiente em quadráticas, nas quais a razão de curvaturas emerge como o número de condicionamento e fixa o passo ótimo na :eqref:`eq_mdl-opt-optimal-step`. Por fim, introduzimos o momento e deduzimos sua lei de convergência com $\sqrt\kappa$ na :eqref:`eq_mdl-opt-hb-rate`. Ao longo de toda esta seção, nossos métodos apenas respeitam a curvatura sem modelá-la; métodos que modelam diretamente a curvatura, como o método de Newton, aparecem na :numref:`sec_mdl-curvature-methods`. Também supomos gradientes exatos aqui, deixando os gradientes ruidosos do treinamento em minilotes para a :numref:`sec_mdl-stochastic-gradient-methods`. Todo o código abaixo usa apenas NumPy puro, de modo que cada atualização pode ser lida diretamente em correspondência com sua equação.

<!--en:7ad2277a-->
## Direções de Descida e Suavidade

<!--en:c6f64149-->
Todo passo de gradiente responde a duas perguntas: para que lado ir e quão longe avançar. A primeira tem resposta imediata a partir da expansão de Taylor de primeira ordem. A segunda exige saber quão rapidamente o próprio gradiente pode mudar — uma hipótese que transforma uma aproximação linear local em garantia para passos de comprimento finito.

<!--en:2badfefb-->
### A Direção de Descida Mais Íngreme

<!--en:ffdb048f-->
Em nosso exemplo inicial, caminhamos ao longo de $-\nabla f$ sem perguntar se outra direção poderia ser melhor. Para ver por que o gradiente negativo é a escolha natural, expanda $f : \mathbb{R}^d \to \mathbb{R}$ em primeira ordem. Um pequeno passo de tamanho $\eta > 0$ ao longo de uma direção $\mathbf{d}$ altera o valor da função em

<!--en:085324e4-->
Em primeira ordem, a variação é simplesmente $\eta$ vezes a derivada direcional $\nabla f(\mathbf{x})^\top \mathbf{d}$. Dizemos que $\mathbf{d}$ é uma **direção de descida** em $\mathbf{x}$ sempre que $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$.

<!--en:f16c6ba1-->
**Proposição (direções de descida e a mais íngreme).** *Seja $f$ diferenciável em $\mathbf{x}$ com $\nabla f(\mathbf{x}) \neq \mathbf{0}$.*

<!--en:f51e7d57-->
1. *Se $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$, então $f(\mathbf{x} + \eta\,\mathbf{d}) < f(\mathbf{x})$ para todo $\eta > 0$ suficientemente pequeno.*

<!--en:915e23af-->
2. *Entre todos os vetores unitários, a derivada direcional é minimizada de modo único pelo gradiente negativo normalizado:*

<!--en:9fda6ef0-->
**Demonstração.** Para a primeira afirmação, defina $\varphi(\eta) = f(\mathbf{x} + \eta\,\mathbf{d})$. Pela regra da cadeia, $\varphi'(0) = \nabla f(\mathbf{x})^\top \mathbf{d} < 0$, de modo que o quociente de diferenças $(\varphi(\eta) - \varphi(0))/\eta$ é estritamente negativo para todo $\eta > 0$ suficientemente pequeno; logo, $\varphi(\eta) < \varphi(0)$. Para a segunda afirmação, a desigualdade de Cauchy–Schwarz fornece $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|\,\|\mathbf{d}\| = -\|\nabla f(\mathbf{x})\|$ para todo vetor unitário $\mathbf{d}$, com igualdade se e somente se $\mathbf{d}$ for um múltiplo escalar negativo de $\nabla f(\mathbf{x})$. O único vetor unitário desse tipo é $-\nabla f(\mathbf{x})/\|\nabla f(\mathbf{x})\|$, e ele atinge a cota. $\blacksquare$

<!--en:11b66a64-->
Em nossa tigela inicial, a direção unitária mais íngreme em $(2, 1)$ é $-(2, 10)/\sqrt{104} = (-0.196, -0.981)$, com inclinação $-\|\nabla f\| = -10.198$. A direção coordenada $(-1, 0)$ também aponta encosta abaixo, mas com inclinação muito mais suave de $-2$. De fato, as direções de descida preenchem todo o semiespaço aberto dos vetores que formam ângulo agudo com $-\nabla f$; o gradiente negativo simplesmente seleciona a mais íngreme. Como esse resultado governa inclinações (o limite de passos infinitesimalmente curtos), verificamos a seguir com que fidelidade essas inclinações preveem a queda real ao longo de um pequeno passo finito, $\eta = 0.01$, em quatro direções unitárias.

<!--en:ca1de743-->
Em $\eta = 0.01$, cada variação real concorda com $\eta$ vezes a inclinação direcional com erro inferior a um por cento, de modo que o modelo de primeira ordem é um guia confiável para passos curtos. A diferenciabilidade não promete nada além disso: uma queda para passos suficientemente pequenos. Quão pequeno é “suficientemente pequeno” é a pergunta que abordamos a seguir.

<!--en:9cc17f4a-->
### Suavidade e o Lema de Descida

<!--en:da9c59ce-->
A **descida de gradiente** repete o passo de descida mais íngreme com um **tamanho de passo** (ou taxa de aprendizado) fixo $\eta > 0$:

<!--en:7a5226f7-->
Ao longo de toda esta seção, $k$ indexa as iterações e abreviamos $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$. A expansão de Taylor de primeira ordem justificou a direção $-\mathbf{g}_k$, mas não diz até onde confiar nela: assim que o iterado avança o suficiente para que o gradiente mude significativamente, $\mathbf{g}_k$ deixa de descrever $f$. Para certificar um tamanho de passo finito, precisamos de uma cota sobre a velocidade com que o gradiente pode variar.

<!--en:6293e642-->
**Definição ($L$-suavidade).** Uma função diferenciável $f$ é **$L$-suave** se seu gradiente varia no máximo $L$ por unidade de distância:

<!--en:c415e265-->
Quando $f$ é duas vezes continuamente diferenciável, a $L$-suavidade equivale a exigir que todos os autovalores de sua hessiana pertençam a $[-L, L]$. Autovalores limitados implicam a :eqref:`eq_mdl-opt-smoothness` ao integrarmos a hessiana ao longo do segmento de reta de $\mathbf{y}$ até $\mathbf{x}$, e a recíproca decorre tomando o limite de um quociente de diferenças (veja o Exercício :exref:`ex_mdl-gradient-based-optimization-smoothness-constants`a). Em resumo, $L$ limita a curvatura em todas as direções. Nossa tigela inicial tem hessiana constante $\mathrm{diag}(1, 10)$, logo $L = 10$. Em contrapartida, uma função cuja curvatura cresce sem limite não possui constante global de suavidade: $\tfrac14 x^4$ tem $f''(x) = 3x^2$, de modo que não existe $L$ global finito. Trataremos esse caso logo adiante usando busca linear por retrocesso.

<!--en:71281cbf-->
A suavidade eleva o plano tangente local a uma cota superior global — um teto quadrático:

<!--en:3edee3cc-->
Geometricamente, o gráfico de $f$ jamais pode subir acima de seu plano tangente em $\mathbf{x}$ por mais do que $\tfrac{L}{2}$ vezes a distância quadrática. Antes de demonstrarmos essa desigualdade, substitua um passo de gradiente $\mathbf{y} = \mathbf{x} - \eta\,\mathbf{g}$ e observe a competição entre os dois termos. A redução linear de primeira ordem $\eta\,\|\mathbf{g}\|^2$ cresce proporcionalmente a $\eta$, ao passo que a penalidade quadrática de curvatura $\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ cresce como $\eta^2$. Para $\eta$ pequeno, vence a redução linear; em $\eta = 2/L$, os dois termos cancelam-se exatamente.

<!--en:018bd01e-->
**Proposição (lema de descida).** *Se $f$ é $L$-suave, então o passo de gradiente da :eqref:`eq_mdl-opt-gd-step` satisfaz*

<!--en:0e55d43e-->
*Em particular, $f$ decresce estritamente sempre que $0 < \eta < 2/L$ e $\mathbf{g}_k \neq \mathbf{0}$. A redução garantida é maximizada em $\eta = 1/L$, em que $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$.*

<!--en:ef0294e1-->
**Demonstração.** Primeiro estabelecemos o teto quadrático da :eqref:`eq_mdl-opt-quadratic-ceiling`. Restrinja $f$ ao segmento de reta entre $\mathbf{x}$ e $\mathbf{y}$ por meio de $\psi(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$ para $t \in [0, 1]$, de modo que $\psi'(t) = \nabla f(\mathbf{x} + t(\mathbf{y}-\mathbf{x}))^\top (\mathbf{y} - \mathbf{x})$. Aplicar o teorema fundamental do cálculo, Cauchy–Schwarz e a condição de Lipschitz da :eqref:`eq_mdl-opt-smoothness` produz

<!--en:6ce317e1-->
Substituir o passo de gradiente $\mathbf{y} = \mathbf{x}_k - \eta\,\mathbf{g}_k$ fornece

<!--en:97b8ac03-->
O fator $\eta(1 - L\eta/2)$ é estritamente positivo se e somente se $0 < \eta < 2/L$, e atinge seu máximo em $\eta = 1/L$. $\blacksquare$

<!--en:21f0cd1a-->
Observe que a demonstração compara apenas gradientes entre $\mathbf{x}_k$ e pontos ao longo do segmento até $\mathbf{x}_{k+1}$, bastando portanto que $\nabla f$ seja $L$-Lipschitz nesse segmento. Testemos o lema em nossa tigela inicial, na qual $\|\mathbf{g}\|^2 = 104$ e $L = 10$. Em $\eta = 1/L = 0.1$, a cota garante $f \le 7 - 104/20 = 1.8$. Em $\eta = 0.01$, garante $f \le 7 - 104 \cdot 0.01 \cdot 0.95 = 6.012$. Em $\eta = 0.25 > 2/L$, o fator $1 - L\eta/2$ torna-se negativo e a cota sobe acima do valor inicial, não oferecendo garantia alguma. Quão justas são essas cotas em comparação com os valores que os três passos realmente atingem?

<!--en:509e9a9b-->
Para os dois passos estáveis, as cotas são notavelmente justas: $6.0102$ fica logo abaixo de $6.012$, e $1.62$ situa-se com folga limpa abaixo de $1.8$. Em $\eta = 0.25$, a cota $13.5$ fica bem acima do valor inicial $f = 7$, e de fato o passo ultrapassa o mínimo e sobe para $12.375$. A :numref:`fig_mdl-opt-descent-lemma-slice` traça ambas as curvas em função de $\eta$. Ao longo da direção de busca, $\mathbf{g}^\top\mathrm{diag}(1, 10)\,\mathbf{g} = 1004$, de modo que a função objetivo verdadeira é a parábola $7 - 104\,\eta + 502\,\eta^2$, enquanto o teto quadrático é $7 - 104\,\eta + 520\,\eta^2$. As duas parábolas ficam tão coladas uma à outra porque esse gradiente aponta quase ao longo do eixo rígido, onde a curvatura direcional é próxima de $L$.

<!--en:9a138444-->
![O lema de descida no exemplo inicial. Ao longo de $-\mathbf{g}$ a partir de $(2,1)$, a função objetivo verdadeira é a parábola inferior e o teto quadrático $f-\eta\|\mathbf{g}\|^2+\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ é a superior, tangente em $\eta=0$. Minimizar o teto em $\eta=1/L=0.1$ garante $f\le 1.8$, e o passo alcança $1.62$. Além de $2/L=0.2$, o teto sobe acima do valor inicial e não promete nada; em $\eta=0.25$, a função objetivo sobe para $12.4$.](../img/mdl-opt-descent-lemma-slice.svg)

<!--en:34f134c7-->
Em resumo, o passo $\eta = 1/L$ minimiza o teto quadrático, e $f$ tem a garantia de permanecer abaixo desse teto. A :numref:`sec_mdl-single_variable_calculus` desenvolve o mesmo argumento geométrico em uma variável.

<!--en:c7df1c87-->
### Pontos Estacionários sem Convexidade

<!--en:190a3f20-->
Surpreendentemente, apenas o lema de descida, sem nenhuma hipótese de convexidade, já impõe um limite quantitativo a uma execução longa: o gradiente não pode permanecer grande para sempre.

<!--en:340e8d12-->
**Proposição (a descida de gradiente encontra pontos aproximadamente estacionários).** *Seja $f$ uma função $L$-suave e limitada inferiormente por $f_{\mathrm{low}}$, e execute a :eqref:`eq_mdl-opt-gd-step` com $\eta = 1/L$. Então, para todo $K \ge 1$,*

<!--en:03e6b2b2-->
**Demonstração.** Em $\eta = 1/L$, o lema de descida rearranja-se em $\|\mathbf{g}_k\|^2 \le 2L\,(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1}))$. Somando sobre $k = 0, \ldots, K-1$, o lado direito forma uma soma telescópica igual a $2L\,(f(\mathbf{x}_0) - f(\mathbf{x}_K)) \le 2L\,(f(\mathbf{x}_0) - f_{\mathrm{low}})$. Como o mínimo de $K$ números é no máximo sua média, dividir por $K$ fornece a cota. $\blacksquare$

<!--en:15085452-->
Assim, entre os primeiros $K$ iterados, pelo menos um tem norma quadrática do gradiente $O(1/K)$, usando nada além de uma cota inferior sobre $f$ e uma constante de suavidade. Tenha em mente que esse resultado pressupõe um $L$ global; redes com ReLU não são suaves, de modo que para elas a cota serve como modelo idealizado em vez de garantia formal.

<!--en:80db5be2-->
Um gradiente pequeno, contudo, não garante um mínimo. Considere $f(x, y) = \tfrac12 x^2 + \cos y$, limitada inferiormente por $-1$ e $1$-suave (sua hessiana $\mathrm{diag}(1, -\cos y)$ tem autovalores em $[-1, 1]$). Iniciar a descida de gradiente com $\eta = 1$ em $(1, 0)$ leva $x$ a $0$ em um único passo e nunca altera $y$, já que $\partial f/\partial y = -\sin y$ anula-se em $y = 0$. O algoritmo para em $(0, 0)$ com $f = 1$ — um ponto de sela onde $f$ se curva para cima ao longo de $x$ e para baixo ao longo de $y$, longe do verdadeiro valor mínimo $-1$ em $(0, \pi)$. O teorema continua válido porque o gradiente se anula no ponto de sela, mas não consegue informar que tipo de ponto estacionário alcançamos. A própria estagnação é um acidente do ponto inicial. Comece em $(1, y_0)$ com qualquer $y_0 \neq 0$ pequeno, e cada passo $y \leftarrow y + \eta \sin y$ afastará $y$ de $0$ até a execução estacionar em um mínimo. Em geral, os pontos iniciais a partir dos quais a descida de gradiente converge para um ponto de sela com alguma direção de curvatura negativa formam um conjunto de medida nula (veja a :numref:`subsec_opt-intro-saddles`), de modo que uma inicialização aleatória o evita, embora os iterados possam demorar bastante perto dele. Para funções objetivo convexas, essa questão não surge: todo ponto estacionário é automaticamente um mínimo global (veja a :numref:`sec_mdl-convexity`).

<!--en:0e939d12-->
### Busca Linear por Retrocesso

<!--en:4462ad16-->
Usar $\eta = 1/L$ pressupõe que conheçamos $L$. Na prática, raramente o conhecemos e, mesmo quando existe um $L$ global, a curvatura local varia ao longo da paisagem de perda, tornando excessivamente conservadora uma única constante global. Uma **busca linear** adapta o tamanho de passo em tempo de execução. Dado um passo candidato $\eta$, ela aceita o passo apenas se a queda real atingir pelo menos uma fração fixa $c \in (0, 1)$ da queda prevista pelo modelo de primeira ordem — a **condição de Armijo** (ou condição de descida suficiente) :cite:`Armijo.1966`:

<!--en:dc35ef3d-->
O lado direito é simplesmente a previsão linear de Taylor com sua inclinação reduzida pelo fator $c$. O **retrocesso** parte de um passo candidato otimista $\eta_0$ e divide $\eta$ repetidamente pela metade até que a :eqref:`eq_mdl-opt-armijo` seja satisfeita. Pelo lema de descida, o teste tem a garantia de passar assim que $1 - L\eta/2 \ge c$, ou de forma equivalente $\eta \le 2(1-c)/L$. Consequentemente, o laço termina sempre após um número finito de divisões por dois e retorna um passo $\eta \ge \min\big(\eta_0,\, (1-c)/L\big)$ — a menos de um fator dois do limiar teórico — sem precisar jamais conhecer $L$ de antemão.

<!--en:f8be104c-->
Melhor ainda, essa garantia exige $L$ apenas na região que os iterados de fato visitam. Tome a quártica $f(x) = \tfrac14 x^4$, que não possui $L$ global, partindo de $x_0 = 3$ com $c = \tfrac12$. Como o retrocesso nunca aumenta $f$, todo iterado permanece em $[-3, 3]$, onde $f''(x) = 3x^2 \le 27$. Um passo candidato com $\eta \le 1/27$ leva $x$ a $x(1 - \eta x^2)$, que fica entre $\tfrac23 x$ e $x$, mantendo todo o segmento dentro de $[-3, 3]$ de modo que $L = 27$ basta localmente. Como a curvatura da quártica é alta longe da origem e se anula perto de zero, nenhum tamanho de passo fixo único serve para toda a trajetória. Comparemos ambas as estratégias a partir de $x_0 = 3$: um passo fixo $\eta = 0.3$ (que seria completamente seguro perto da origem) e o retrocesso partindo de $\eta_0 = 1$.

<!--en:b9516343-->
O passo fixo explode imediatamente: após apenas seis iterações, $|x_6| \approx 6.5 \times 10^{103}$. Como a atualização $x \mapsto x(1 - \eta x^2)$ reduz $|x|$ se e somente se $\eta x^2 < 2$, um passo fixo a partir de $x_0 = 3$ converge para $\eta < 2/9 \approx 0.22$ e diverge acima disso. Repare que esse limiar de estabilidade é $2/9$, e não $2/f''(x_0) = 2/27$; a regra $2/f''(x_0)$ pertence às quadráticas. Um passo em direção à origem sente a média de $f''$ entre $0$ e $x$ (que é $x^2$) em vez de seu valor de pico $3x^2$. O lema de descida precisa proteger-se contra a curvatura de pior caso ao longo do segmento e, portanto, certifica apenas um terço da verdadeira faixa segura.

<!--en:8bbb6eb0-->
O retrocesso, em contraste, aceita $0.031$ no primeiro passo. Sua tentativa anterior, $0.0625$, reprova no teste de Armijo, que nessa quártica vale se e somente se $\eta x^2 \le 0.456$ (cerca de $\eta \le 0.05$ em $x_0 = 3$). À medida que o iterado se aproxima da origem e a curvatura se achata, os passos aceitos crescem automaticamente ($0.0625, 0.125, 0.25, 0.5, 1.0$, cada um próximo de $0.3/x^2$), pois a busca linear sonda a curvatura local durante o percurso. O treinamento em aprendizado profundo raramente usa retrocesso, já que a perda em minilote é ruidosa demais para comparar com segurança dois passos candidatos e cada tentativa custa uma passagem direta extra. Em vez disso, o treinamento costuma especificar o tamanho de passo de antemão por meio de um cronograma (veja a :numref:`sec_scheduler`).

<!--en:c2afc66a-->
### Suavidade Relaxada e Corte de Gradiente

<!--en:74d2d8d9-->
Um cronograma não consegue reagir quando o iterado entra em uma região de alta curvatura. A salvaguarda usada no treinamento para isso é o corte de gradiente, e a quártica mostra por que ele funciona. A curvatura $f''(x) = 3x^2$ é ilimitada, mas só é grande quando o gradiente $f'(x) = x^3$ também é grande: $3x^2 \le 4 + |x|^3$ para todo $x$. Uma função duas vezes diferenciável é **$(L_0, L_1)$-suave** se sua curvatura é limitada dessa forma por seu gradiente :cite:`Zhang.He.Sra.ea.2020`:

<!--en:a264463f-->
em que a norma à esquerda é o maior autovalor em módulo da hessiana. Fixar $L_1 = 0$ recupera a $L$-suavidade, e a quártica qualifica-se com $L_0 = 4$ e $L_1 = 1$. Sob essa condição, o passo que o lema de descida consegue certificar deixa de ser uma constante $1/L$. Ele passa a ser da ordem de $1/(L_0 + L_1\|\mathbf{g}\|)$: um passo fixo quando o gradiente é pequeno e uma *distância* fixa $\eta\,\|\mathbf{g}\|$ da ordem de $1/L_1$ quando ele é grande. O corte de gradiente, que substitui $\mathbf{g}$ por $\min(1, c/\|\mathbf{g}\|)\,\mathbf{g}$ para um limiar $c$, dá passos exatamente dessa forma sem custo adicional. Na quártica com $c = 1$, o passo $\eta = 0.3$ que divergia antes passa agora a deslocar $x$ em $0.3$ por iteração até que $|x| \le 1$, convergindo a partir daí (veja o Exercício :exref:`ex_mdl-gradient-based-optimization-relaxed-smoothness`).

<!--en:544a7560-->
## O Modelo Quadrático e o Número de Condicionamento

<!--en:59dcafc2-->
Na abertura, prometemos explicar por que uma bacia leva $69$ passos e outra leva $6{,}908$. Ambos os objetivos são quadráticos e, em uma função quadrática, podemos resolver a descida de gradiente em forma fechada. Notavelmente, a contagem de iterações resume-se a uma única grandeza: a razão entre a maior e a menor curvatura.

<!--en:0ecb335e-->
### Vales Mal Condicionados

<!--en:17992a6e-->
Antes de escrever qualquer álgebra, observe a :numref:`fig_mdl-opt-gd-bowl-vs-valley`, que contrasta a descida de gradiente em duas funções quadráticas. Em uma bacia redonda, os iterados avançam quase em linha reta até o mínimo. Em um vale alongado, as paredes são íngremes enquanto o fundo é plano: qualquer passo próximo ao teto de estabilidade imposto pelas paredes ultrapassa o vale e ricocheteia de parede em parede, avançando a passos mínimos ao longo do fundo. O resultado é a clássica trajetória em zigue-zague. (O vale mostrado usa $\mathrm{diag}(1, 20)$ com $\eta = 0.097$, logo abaixo de seu teto de estabilidade $0.1$, produzindo os fatores de contração indicados na legenda.)

<!--en:4d3bf1db-->
![Descida de gradiente em duas funções quadráticas $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$. Esquerda: em uma bacia bem condicionada, os iterados seguem quase em linha reta até o mínimo. Direita: em um vale mal condicionado, um passo próximo ao teto de estabilidade faz o modo íngreme ultrapassar o mínimo e alternar de sinal (fator $-0.94$) enquanto o eixo lento contrai apenas $0.90$ por passo.](../img/mdl-opt-gd-bowl-vs-valley.svg)

<!--en:5aed6a80-->
As funções quadráticas merecem uma análise completa porque toda função suave se parece com uma delas perto de um mínimo estrito. Em torno de um minimizador $\mathbf{x}^\star$ com hessiana definida positiva $\mathbf{A}$, a expansão de Taylor de segunda ordem aproxima $f$ por $f(\mathbf{x}^\star) + \tfrac12 (\mathbf{x}-\mathbf{x}^\star)^\top \mathbf{A}\, (\mathbf{x}-\mathbf{x}^\star)$. Deslocando o minimizador para a origem e descartando a constante aditiva, resta nosso problema modelo:

<!--en:41e611fb-->
Seu gradiente é $\mathbf{A}\mathbf{x}$ e sua hessiana é $\mathbf{A}$, de modo que sua constante de suavidade é simplesmente $L = \lambda_{\max}$. A razão entre a maior e a menor curvatura,

<!--en:ac051a53-->
é o **número de condicionamento** do problema. Ele vale $10$ para nossa bacia inicial $\mathrm{diag}(1, 10)$ e $10^3$ para o exemplo recorrente do capítulo. Como $\mathbf{A}$ é simétrica definida positiva, $\kappa$ coincide com a razão de valores singulares $\kappa(\mathbf{A})$ introduzida na :numref:`subsec_mdl-condition-number`.

<!--en:b2a1dc71-->
### Contração por Modo e o Teto de Estabilidade

<!--en:2a04ace3-->
O zigue-zague na :numref:`fig_mdl-opt-gd-bowl-vs-valley` decorre diretamente do teto de tamanho de passo imposto pela direção mais íngreme. Para determinar esse teto com precisão e ver quão severamente ele desacelera a direção plana, vamos resolver a descida de gradiente em uma quadrática de forma exata — começando, como sempre, com uma única variável.

<!--en:d3250905-->
Tome $f(u) = \tfrac{\lambda}{2} u^2$ com $\lambda > 0$. Um passo de gradiente leva $u_k$ a $u_{k+1} = u_k - \eta\lambda u_k$, de modo que

<!--en:82e5f3fd-->
Cada iteração simplesmente multiplica o erro pelo mesmo fator escalar $1 - \eta\lambda$. A convergência ocorre se e somente se $|1 - \eta\lambda| < 1$, o que significa $0 < \eta < 2/\lambda$. No ponto ideal $\eta = 1/\lambda$, o iterado atinge $0$ em um único passo. Para $1/\lambda < \eta < 2/\lambda$, o fator é negativo, de modo que $u_k$ inverte de sinal a cada passo enquanto encolhe em direção a zero. Para $\lambda = 10$, por exemplo, $\eta = 0.1$ produz o fator $0$, $\eta = 0.19$ produz $-0.9$ e $\eta = 0.21$ produz $-1.1$, que diverge.

<!--en:99c3e351-->
A quadrática $d$-dimensional mantém exatamente a mesma estrutura. Como $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$, a atualização da :eqref:`eq_mdl-opt-gd-step` torna-se

<!--en:3b20366c-->
Cada passo aplica o mesmo operador linear, de modo que após $k$ passos temos $\mathbf{x}_k = (\mathbf{I} - \eta\mathbf{A})^k\mathbf{x}_0$. Como $\mathbf{A}$ é simétrica, ela admite uma base ortonormal de autovetores (:numref:`sec_mdl-eigendecompositions`). Expresse $\mathbf{x}_k$ nessa autobase com coordenadas $u_i^{(k)}$. A matriz $\mathbf{I} - \eta\mathbf{A}$ compartilha os mesmos autovetores com autovalores $1 - \eta\lambda_i$, de modo que as coordenadas se desacoplam completamente e evoluem de forma independente:

<!--en:fde67aa1-->
Assim, a descida de gradiente em uma quadrática $d$-dimensional nada mais é do que $d$ cópias independentes da recursão de uma variável — uma para cada autovalor, ou **modo**. Duas consequências decorrem imediatamente dos fatores $1 - \eta\lambda_i$:

<!--en:e66e3b1a-->
* **Convergência** exige $|1 - \eta \lambda_i| < 1$ para cada modo, o que se reduz a $0 < \eta < 2/\lambda_{\max} = 2/L$. Esse limiar é o **teto de estabilidade**. Em funções quadráticas, a cota $2/L$ que o lema de descida garantiu como suficiente também é estritamente necessária. Se $\eta$ ultrapassar esse valor, o fator do modo mais rígido cai abaixo de $-1$: essa coordenada oscila com amplitude crescente mesmo enquanto todos os outros modos decaem de forma limpa.

<!--en:83bb6276-->
* **Velocidade** é governada pelo modo mais lento. A norma do erro decai como $\rho(\eta)^k$, em que $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ é o **raio espectral** de $\mathbf{I} - \eta\mathbf{A}$ — a maior magnitude de autovalor.

<!--en:368941cf-->
Em $\mathbf{A} = \mathrm{diag}(1, 10)$, o teto de estabilidade é $\eta = 0.2$. Antes de executar a varredura abaixo, preveja qual tamanho de passo deixa o menor erro após $60$ passos a partir de $(1, 1)$: o cauteloso $0.02$, o favorito do lema de descida $0.1 = 1/L$ ou algo mais próximo do teto?

<!--en:253a9101-->
O cauteloso $\eta = 0.02$ é seguro, mas lento ($\rho = 0.98$, deixando um erro de $0.3$ após $60$ passos). Em $\eta = 0.1$, o modo rígido desaparece em um único passo, mas o modo lento ainda limita a taxa global a $\rho = 0.9$. Curiosamente, $\eta = 0.19$ compartilha exatamente a mesma taxa $\rho = 0.9$, pela razão oposta: agora o modo rígido oscila com fator $-0.9$. Entre eles, $\eta = 2/11 \approx 0.182$ equilibra ambos os extremos e supera todas as outras escolhas por duas ordens de grandeza ($\rho = 0.818$, erro $8.3 \times 10^{-6}$). Exatamente no teto $\eta = 0.2$, o modo rígido tem fator $-1$, alternando entre $\pm 1$ indefinidamente, de modo que $\|\mathbf{x}_{60}\| = 1.0$. Basta avançar um pouco além, para $\eta = 0.21$, e sessenta iterações inflam o erro para $3 \times 10^{2}$.

<!--en:6d5bee82-->
### O Passo Ótimo

<!--en:4ae17cd2-->
Dentro da faixa estável, qual tamanho de passo fixo $\eta$ converge mais rápido? A varredura aponta diretamente para a resposta: equilibrar os dois modos extremos. Para qualquer $\eta$ fixo, a aplicação $\lambda \mapsto |1 - \eta\lambda|$ traça uma forma em V com vértice em $\lambda = 1/\eta$. No intervalo $[\lambda_{\min}, \lambda_{\max}]$, uma função em forma de V atinge seu máximo em uma das extremidades, logo $\rho(\eta) = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$. Uma vez que $\eta$ ultrapassa $1/\lambda_{\max}$, aumentá-lo ainda mais ajuda o modo lento em $\lambda_{\min}$ enquanto prejudica o modo rígido em $\lambda_{\max}$.

<!--en:4f4ad9d4-->
**Proposição (passo fixo ótimo em uma quadrática).** *Para $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$, o fator de convergência $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ é minimizado por*

<!--en:865c33dc-->
**Demonstração.** Para todo $\eta$, temos $\rho(\eta) \ge \max(1 - \eta\lambda_{\min},\, \eta\lambda_{\max} - 1)$, e o máximo entre dois números é no mínimo qualquer combinação convexa deles. Escolhendo os pesos $\lambda_{\max}/(\lambda_{\min}+\lambda_{\max})$ e $\lambda_{\min}/(\lambda_{\min}+\lambda_{\max})$, os termos em $\eta$ se cancelam de forma exata:

<!--en:2b9d00d6-->
A igualdade ocorre apenas quando os dois termos coincidem, $1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1$, cuja solução é $\eta = \eta^\star$. Em $\eta^\star$, ambas as extremidades valem $(\kappa - 1)/(\kappa + 1)$, e a forma em V mantém todo autovalor interior abaixo dessa altura, de modo que a cota é atingida. $\blacksquare$

<!--en:03a7eea2-->
A :numref:`fig_mdl-opt-eta-tent` ilustra essa demonstração em $\mathrm{diag}(1, 10)$: o V ótimo é aquele cujas duas extremidades ficam na mesma altura. Aqui $\eta^\star = 2/11$ e $\rho = 9/11 = 0.818$, de modo que ganhar seis dígitos leva $\log 10^6/\log(11/9) \approx 69$ passos. No exemplo recorrente do capítulo ($\kappa = 1000$), $\rho = 999/1001$, e esses mesmos seis dígitos exigem $6{,}908$ passos.

<!--en:6c436804-->
![Os fatores de contração por modo $|1-\eta\lambda|$ formam um V com vértice em $\lambda = 1/\eta$, e o fator de convergência $\rho(\eta)$ é o maior de seus valores nos autovalores extremos $\lambda_{\min} = 1$ e $\lambda_{\max} = 10$. Escolher $\eta = 0.1$ elimina o modo rígido imediatamente, mas deixa o modo lento contraindo a $0.9$; o passo ótimo $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ iguala ambas as extremidades em $(\kappa-1)/(\kappa+1) = 9/11$. Reduzir qualquer uma das extremidades elevaria a outra.](../img/mdl-opt-eta-tent.svg)

<!--en:65536caa-->
Quando $\kappa = 1$ (uma bacia perfeitamente redonda), $\rho = 0$ e um único passo atinge o mínimo. Para $\kappa$ grande, $(\kappa-1)/(\kappa+1) \approx 1 - 2/\kappa$, logo $\log(1/\rho) \approx 2/\kappa$, e reduzir o erro por um fator $\epsilon$ leva cerca de $\tfrac{\kappa}{2}\log\tfrac1\epsilon$ iterações: **a contagem de iterações da descida de gradiente cresce linearmente com o número de condicionamento**. O gargalo é fácil de enxergar em uma frase: a estabilidade obriga o passo a obedecer ao modo mais rígido, $\eta \lesssim 2/\lambda_{\max}$, deixando o modo mais plano avançar apenas $\eta\,\lambda_{\min} \approx 2/\kappa$ por iteração.

<!--en:31255647-->
Em $\eta^\star$, o fator $\rho$ é ainda mais forte do que uma taxa assintótica. Em $\mathrm{diag}(1, 10)$, os dois fatores por modo são $+9/11$ e $-9/11$ (a linha $\eta = 2/11$ da varredura): o modo lento contrai monotonicamente enquanto o modo rígido alterna de sinal. Como ambas as coordenadas encolhem pela mesma magnitude, $\|\mathbf{x}_k\|$ contrai por $(\kappa-1)/(\kappa+1)$ em absolutamente cada passo, não apenas em média.

<!--en:44b82a2f-->
### O Limiar da Estabilidade

<!--en:2d254bb2-->
O teto de estabilidade sugere uma receita simples para redes neurais: calcule a **nitidez** (sharpness), o maior autovalor da hessiana $\lambda_{\max}(\nabla^2 f)$, e defina $\eta < 2/\lambda_{\max}$. Na prática, o treinamento de uma rede neural não coopera, pois a hessiana evolui ao longo da trajetória. Sob descida de gradiente em lote completo, a nitidez tipicamente sobe até atingir cerca de $2/\eta$ e passa a oscilar logo em torno desse limiar; enquanto isso, a perda diminui no longo prazo mesmo saltando para cima em muitos passos individuais :cite:`Cohen.Kaur.Li.ea.2021`. A :numref:`subsec_gd-edge-of-stability` executa esse experimento em uma pequena rede $\tanh$ e o examina em detalhe. Aqui fazemos uma pergunta mais específica: quanto desse comportamento nosso modelo quadrático explica?

<!--en:6f4c89ba-->
Cerca de metade. Na autobase da hessiana, o multiplicador do modo principal é $1 - \eta\lambda_{\max}$, que cai abaixo de $-1$ precisamente quando $\lambda_{\max} > 2/\eta$. Essa coordenada passa então a alternar de sinal com amplitude crescente, explicando como uma perda com tendência geral de queda pode apresentar picos em passos individuais. Em uma quadrática fixa, porém, esse crescimento explodiria para o infinito. O que puxa a nitidez de volta para baixo está fora da aproximação quadrática: o termo de Taylor de terceira ordem, que o modelo quadrático ignora, converte a oscilação em uma deriva gradual rumo a regiões mais planas de menor nitidez :cite:`Damian.Nichani.Lee.2023`. O Exercício :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum` mostra que adicionar momento desloca esse limiar de estabilidade para $(2 + 2\beta)/\eta$.

<!--en:8dcf4f5e-->
### Das Quadráticas às Funções Convexas

<!--en:1e769f29-->
O que se estende além das quadráticas é a dependência linear em relação a $\kappa$. Uma função diferenciável é convexa se permanece sobre ou acima de cada um de seus planos tangentes, e $\mu$-fortemente convexa se os supera por uma margem quadrática, $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y} - \mathbf{x}\|^2$ para todos $\mathbf{x}, \mathbf{y}$; a :numref:`sec_mdl-convexity` desenvolve ambas as noções. Se $f$ é $L$-suave e $\mu$-fortemente convexa, então em cada ponto ela fica ensanduichada entre duas quadráticas de curvaturas $\mu$ e $L$. A razão $\kappa = L/\mu$ substitui $\lambda_{\max}/\lambda_{\min}$, e a descida de gradiente com $\eta = 1/L$ satisfaz

<!--en:733f0037-->
o que novamente requer $O(\kappa\log\tfrac1\epsilon)$ iterações. Se $f$ é suave e convexa sem ser fortemente convexa, a descida de gradiente ainda converge para o ótimo global, embora na taxa sublinear mais lenta $O(1/k)$; se descartarmos totalmente a convexidade, resta apenas a cota de estacionariedade da :eqref:`eq_mdl-opt-stationarity-rate`. As demonstrações apoiam-se em convexidade e são desenvolvidas na :numref:`subsec_mdl-convergence-rates`, que também compara essas cotas gerais com a taxa mais justa atingida em quadráticas.

<!--en:49d722bd-->
## Momento e Aceleração

<!--en:a30d1252-->
A descida de gradiente requer $O(\kappa)$ iterações porque um único tamanho de passo precisa acomodar simultaneamente os modos mais rígido e mais plano. O momento mantém a mesma única avaliação de gradiente por passo, mas altera a regra de atualização para que ambos os modos possam contrair à mesma taxa.

<!--en:3d92a1fc-->
### Momento da Bola Pesada

<!--en:5b5bdcfc-->
A geometria do vale sugere imediatamente o que mudar. Ao longo das paredes íngremes, gradientes consecutivos apontam em sentidos opostos (o zigue-zague na :numref:`fig_mdl-opt-gd-bowl-vs-valley`), de modo que tirar a média dos gradientes recentes cancela a oscilação. Ao longo do fundo plano, gradientes consecutivos são pequenos, mas consistentemente alinhados, de modo que acumulá-los ganha velocidade. Um mecanismo simples faz as duas coisas: dar ao iterado uma velocidade com memória. O **momento da bola pesada** (heavy-ball momentum) :cite:`Polyak.1964` substitui o passo de gradiente simples por

<!--en:c166b355-->
em que $\beta \in [0, 1)$ é o parâmetro de momento. A velocidade $\mathbf{v}_k$ é uma soma com decaimento exponencial dos gradientes passados. Como $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$, eliminar $\mathbf{v}$ fornece a forma equivalente de dois passos

<!--en:a6ffccb9-->
Cada atualização dá um passo de gradiente e soma $\beta$ vezes o deslocamento anterior; definir $\beta = 0$ recupera a descida de gradiente comum.

<!--en:72aeae36-->
Em uma quadrática, os modos novamente se desacoplam. Em um único modo com gradiente $\lambda u_k$, a atualização de dois passos escreve-se $u_{k+1} = (1 + \beta - \eta\lambda)\, u_k - \beta\, u_{k-1}$, de modo que cada iterado depende de seus dois predecessores. Uma recorrência de segunda ordem dessa forma é a contrapartida discreta de um oscilador harmônico amortecido — uma bola pesada rolando em uma bacia com atrito $1 - \beta$ — em que $\beta$ controla o amortecimento.

<!--en:3e27f3a6-->
A :numref:`fig_mdl-opt-momentum-damping` exibe os três regimes resultantes em $\mathrm{diag}(1, 10)$, todos usando o passo ótimo da descida de gradiente $\eta = 2/11$. Com momento insuficiente, a trajetória faz zigue-zague quase como a descida de gradiente simples. Com a dose exata, ela se acomoda suavemente após uma única ultrapassagem. Com momento excessivo, a bola carrega inércia demais e espirala em torno do mínimo. A seguir, atribuímos taxas exatas de convergência aos três regimes — e descobrimos que atingir a taxa mais rápida possível também pede um tamanho de passo maior.

<!--en:551c4325-->
![Bola pesada no vale com $\kappa=10$, $\tfrac12(x^2+10y^2)$, com as três execuções usando o passo da descida de gradiente $\eta=2/11$. Momento insuficiente faz zigue-zague como a descida de gradiente (o coeficiente do modo rígido $1+\beta-\eta\lambda_{\max}$ é negativo, gerando uma raiz real negativa); o $\beta$ criticamente amortecido para esse passo é o mais rápido; momento excessivo espirala em torno do mínimo. Atingir a taxa ótima em $\sqrt\kappa$ de $0.52$ requer o passo maior $\eta_{\mathrm{HB}}$ da :eqref:`eq_mdl-opt-hb-tuning`, no qual $\beta=0.05$ divergiria.](../img/mdl-opt-momentum-damping.svg)

<!--en:05b2d0a1-->
### A Lei de $\sqrt{\kappa}$

<!--en:dbe43576-->
Mostramos agora que, com o par correto $(\eta, \beta)$, todo modo contrai à taxa idêntica $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$. Para $\kappa = 10$, esse par ótimo é $\beta^\star \approx 0.27$ e $\eta_{\mathrm{HB}} \approx 0.23$, reduzindo o fator de contração de $0.82$ da descida de gradiente para $0.52$ — alcançando seis dígitos em $27$ passos em vez de $69$. Notavelmente, todo o resultado decorre de um único fato algébrico sobre um modo.

<!--en:9f2c41b3-->
**Proposição (a bola pesada contrai cada modo a $\sqrt\beta$).** *Seja $0 < \beta < 1$. Em $f(u) = \tfrac{\lambda}{2}u^2$, os iterados da bola pesada obedecem a $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$. Sempre que $(1 - \sqrt\beta)^2 \le \eta\lambda \le (1 + \sqrt\beta)^2$, ambas as raízes do polinômio característico têm módulo $\sqrt\beta$, e $|u_k| \le C\,k\,\beta^{k/2}$ para $k \ge 1$ e uma constante $C$ dependente de $u_0$, $u_1$ e $\eta\lambda$. O fator linear $k$ é necessário apenas nas duas extremidades, nas quais a raiz é repetida.*

<!--en:85b2d681-->
**Demonstração.** Substitua a solução tentativa $u_k = z^k$ na recorrência e divida por $z^{k-1}$ para obter a equação característica

<!--en:07bb9106-->
O produto das duas raízes é $\beta$. Elas formam um par complexo conjugado sempre que o discriminante $(1 + \beta - \eta\lambda)^2 - 4\beta$ é negativo, isto é, quando $|1 + \beta - \eta\lambda| < 2\sqrt\beta$, o que se rearranja em $(1 - \sqrt\beta)^2 < \eta\lambda < (1 + \sqrt\beta)^2$. Como conjugados complexos $z, \bar z$ satisfazem $|z|^2 = z\bar z = \beta$, ambas as raízes têm módulo $\sqrt\beta$ independentemente de $\lambda$, e a solução geral $u_k = a z^k + b \bar z^k$ satisfaz $|u_k| \le (|a| + |b|)\beta^{k/2}$. Nas duas extremidades, o discriminante se anula e obtemos uma raiz real dupla $(1 + \beta - \eta\lambda)/2 = \pm\sqrt\beta$. Uma raiz repetida $z$ gera a solução geral $u_k = (a + bk)z^k$, o que explica o fator extra $k$. $\blacksquare$

<!--en:035c2353-->
**Corolário (o ajuste).** Coloque os dois modos extremos exatamente nas extremidades do intervalo de raízes complexas: $\eta\lambda_{\min} = (1 - \sqrt\beta)^2$ e $\eta\lambda_{\max} = (1 + \sqrt\beta)^2$. Todo autovalor intermediário cai então dentro do intervalo, de modo que cada modo tem módulo de raiz $\sqrt\beta$. Extraindo as raízes quadradas, obtemos $\sqrt{\eta\lambda_{\max}} - \sqrt{\eta\lambda_{\min}} = 2\sqrt\beta$ e $\sqrt{\eta\lambda_{\max}} + \sqrt{\eta\lambda_{\min}} = 2$. Resolvendo a segunda equação para $\eta$ e dividindo a primeira pela segunda, obtemos $\sqrt\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$. Com o ajuste

<!--en:0d2ce7d5-->
a bola pesada contrai cada modo à taxa

<!--en:a3abe1f7-->
Compare isso com a :eqref:`eq_mdl-opt-optimal-step`: o momento substitui $\kappa$ por $\sqrt\kappa$, reduzindo drasticamente a complexidade de iterações de $O(\kappa \log \tfrac1\epsilon)$ para $O(\sqrt{\kappa} \log \tfrac1\epsilon)$ :cite:`Polyak.1964`. Para $k$ finito, as raízes duplas nos dois modos extremos acrescentam um modesto custo adicional logarítmico: o erro escala como $k\rho^k$, logo, com $\log(1/\rho) \approx 2/\sqrt\kappa$, atingir acurácia $\epsilon$ resolve $k \approx \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$ — a lei assintótica somada a uma correção de ordem $\sqrt\kappa\log\kappa$.

<!--en:e297c5dc-->
A :numref:`fig_mdl-opt-hb-eigenvalues` torna essa demonstração visual para $\kappa = 10$. À esquerda, o módulo da raiz dominante permanece constante em $\sqrt\beta$ ao longo de todo o intervalo de raízes complexas. À direita, no plano complexo, o par de raízes de cada modo situa-se exatamente sobre o círculo de raio $\sqrt{\beta^\star} = 0.52$, ao passo que os multiplicadores reais da descida de gradiente se espalham até $\pm 0.82$. Ao permitir que as raízes saiam do eixo real, o momento faz os modos rígido e plano compartilharem um único módulo pequeno em vez de forçar o modo plano a rastejar a $1 - 2/\kappa$.

<!--en:edabf38e-->
A proposição também explica as taxas exatas das três trajetórias na :numref:`fig_mdl-opt-momentum-damping`, em que $\eta = 2/11$ posiciona os dois modos em $\eta\lambda = 0.18$ e $1.82$. Em $\beta = 0.85$, ambos os modos ficam estritamente dentro do intervalo: a taxa de contração é $\sqrt{0.85} = 0.92$, e as raízes complexas produzem a ultrapassagem em espiral. O menor $\beta$ cujo intervalo ainda captura o modo lento, $\beta = (1 - \sqrt{2/11})^2 \approx 0.33$, é a escolha mais rápida para esse tamanho de passo, atingindo taxa $0.57$. Em $\beta = 0.05$, o intervalo $[0.60, 1.50]$ perde ambos os modos: o modo lento recebe uma raiz real $0.81$, enquanto o modo rígido recebe uma raiz real negativa que inverte de sinal a cada passo — uma alternância que um oscilador físico em tempo contínuo jamais pode produzir.

<!--en:60006109-->
![Bola pesada com o ajuste da :eqref:`eq_mdl-opt-hb-tuning` no exemplo com $\kappa=10$. (a) Para $\beta$ fixo, o módulo da maior raiz é constante em $\sqrt\beta$ onde quer que as raízes sejam complexas; o ajuste ótimo coloca os dois modos extremos nas extremidades desse intervalo. (b) No plano complexo, o par de raízes de cada modo (rotulado por seu autovalor $\lambda$) fica sobre o círculo de raio $\sqrt{\beta^\star}=0.52$, enquanto os fatores da descida de gradiente abrangem $[-0.82,0.82]$ no eixo real. Os modos extremos são raízes duplas, produzindo o fator $k$ no erro.](../img/mdl-opt-hb-eigenvalues.svg)

<!--en:3134804e-->
Observe que esse teorema em $\sqrt\kappa$ vale estritamente para funções quadráticas. :citet:`Lessard.Recht.Packard.2016` construíram uma função unidimensional, suave e fortemente convexa na qual a bola pesada com o ajuste da :eqref:`eq_mdl-opt-hb-tuning` deixa de convergir a partir de certas inicializações, prendendo os iterados em um ciclo limite estável (Exercício :exref:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`). Assim, o uso generalizado do momento da bola pesada em aprendizado profundo :cite:`Sutskever.Martens.Dahl.ea.2013` apoia-se no retrato quadrático local e no sucesso empírico, e não em um teorema de convergência global.

<!--en:a3c89752-->
### Antecipação de Nesterov

<!--en:80323b27-->
Uma pequena modificação recupera uma garantia global: avaliar o gradiente não na posição corrente $\mathbf{x}_k$, mas no ponto antecipado (look-ahead) $\mathbf{x}_k + \beta\,\mathbf{v}_k$ para onde o momento está prestes a nos levar. O **gradiente acelerado de Nesterov** :cite:`Nesterov.1983` atualiza via

<!--en:bfc4090c-->
Esse deslocamento no ponto de avaliação é a única diferença em relação à bola pesada. Intuitivamente, se o momento está prestes a levar o iterado além do mínimo, o gradiente no ponto antecipado já aponta de volta encosta acima e aciona os freios antes que a ultrapassagem ocorra.

<!--en:87987171-->
**Proposição (Nesterov em quadráticas).** *Seja $\kappa = L/\mu$. Com $\eta = 1/L$ e $\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$, todo modo de uma quadrática com autovalores em $[\mu, L]$ tem raízes características de módulo no máximo $1 - 1/\sqrt\kappa$, com uma raiz dupla no modo lento $\lambda = \mu$. Consequentemente, o erro é limitado por $C\,k\,(1 - 1/\sqrt\kappa)^k$.*

<!--en:2e92f57f-->
**Demonstração.** Em um único modo com autovalor $\lambda$, escreva $a = 1 - \eta\lambda \in [0, 1 - 1/\kappa]$. A atualização de velocidade torna-se $v_{k+1} = a\beta v_k - \eta\lambda u_k$, resultando em $u_{k+1} = a u_k + a\beta v_k$. Substituir $v_k = u_k - u_{k-1}$ fornece a recorrência $u_{k+1} = (1 + \beta)a\,u_k - \beta a\,u_{k-1}$, cujo polinômio característico $z^2 - (1 + \beta)a\,z + \beta a$ tem discriminante $a\,[(1 + \beta)^2 a - 4\beta]$. Para nossa escolha de $\beta$, $(1 + \beta)^2 = 4\kappa/(\sqrt\kappa + 1)^2$. No modo lento $a = (\kappa - 1)/\kappa$, o colchete resulta em $4(\kappa - 1)/(\sqrt\kappa + 1)^2 - 4\beta = 4\beta - 4\beta = 0$, gerando uma raiz dupla em $(1 + \beta)a/2 = (\sqrt\kappa - 1)/\sqrt\kappa = 1 - 1/\sqrt\kappa$. Todo modo mais rígido tem um $a$ menor, tornando o colchete estritamente negativo e produzindo raízes complexas (ou raízes em $0$ quando $a = 0$) de módulo $\sqrt{\beta a} < \sqrt{\beta(1 - 1/\kappa)} = 1 - 1/\sqrt\kappa$. $\blacksquare$

<!--en:82d7778b-->
Em quadráticas, o fator de contração de Nesterov é $0.684$ para $\kappa = 10$, $0.900$ para $\kappa = 100$ e $0.968$ para $\kappa = 1000$ — ligeiramente mais lento que $0.519$, $0.818$ e $0.939$ da bola pesada, mas preservando o mesmo escalonamento em $\sqrt\kappa$. Crucialmente, ao contrário da bola pesada, o método de Nesterov mantém suas garantias além das quadráticas, as quais enunciamos aqui sem demonstração :cite:`Nesterov.2018`. Em toda função $\mu$-fortemente convexa e $L$-suave, a atualização de Nesterov com o mesmo $\beta$ constante satisfaz $f(\mathbf{x}_k) - f^\star \le C\,(1 - 1/\sqrt\kappa)^k$. (Atenção às unidades: isso limita a diferença de função $f - f^\star$, que escala como a distância ao quadrado, de modo que seu expoente é metade do expoente na proposição quadrática.) Em funções convexas suaves sem convexidade forte, um cronograma $\beta_k \to 1$ atinge $f(\mathbf{x}_k) - f^\star = O(1/k^2)$, superando a taxa $O(1/k)$ da descida de gradiente. Além disso, essa velocidade não pode ser superada em geral: nenhum método que construa seus iterados unicamente a partir de gradientes passados pode superar $O(1/k^2)$ ou a dependência em $\sqrt\kappa$ no pior caso, desde que a dimensão seja grande em relação ao número de iterações :cite:`Nemirovski.Yudin.1983`. O Exercício :exref:`ex_mdl-gradient-based-optimization-first-order-lower-bound` constrói a função de pior caso que comprova esse limite.

<!--en:b3f46b77-->
Vamos agora verificar as contagens de iterações que citamos no início da seção. Em $\mathrm{diag}(1, \kappa)$ partindo de $(1, 1)$, ganhar seis dígitos deve custar à descida de gradiente cerca de $\tfrac{\kappa}{2}\log 10^6 \approx 6.9\,\kappa$ passos e à bola pesada um pouco mais que $6.9\sqrt\kappa$.

<!--en:e88f2e82-->
A tabela confirma cada previsão. A contagem de passos da descida de gradiente dividida por $\kappa$ permanece cravada em $6.9$, chegando a $6{,}908$ iterações em $\kappa = 1000$, enquanto a bola pesada termina em apenas $315$. Note que a razão $k/\sqrt\kappa$ da bola pesada sobe suavemente ($8.5$, $9.3$, $10.0$) porque cada modo extremo tem uma raiz dupla: sua matriz de iteração $2\times 2$ forma um bloco de Jordan, um autovalor repetido com apenas um único autovetor (:numref:`subsec_mdl-jordan`), cuja $k$-ésima potência introduz o fator $k$. A previsão refinada $k \approx \tfrac{\sqrt\kappa}{2}(\log 10^6 + \log k)$ concorda de perto ($8.6$, $9.2$, $9.8$) e, em $\kappa = 10^4$, a bola pesada leva $1{,}056$ passos, uma razão de $10.6$ (Exercício :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`). As $508$ iterações de Nesterov em $\kappa = 1000$ ficam claramente entre os dois métodos, tal como prevê seu fator de contração $0.968$ frente a $0.939$ da bola pesada. Como os três métodos avaliam apenas um gradiente por passo, a aceleração do momento não custa nenhum trabalho extra de gradiente. Ainda assim, $\sqrt\kappa$ também é o limite do que gradientes sozinhos podem alcançar: pela cota inferior de primeira ordem, nenhum método construído exclusivamente a partir de gradientes passados pode superá-lo em altas dimensões. Eliminar completamente a dependência em relação a $\kappa$ exige um passo que de fato modele a curvatura (:numref:`sec_mdl-curvature-methods`).

<!--en:30ac03ff-->
## Resumo

<!--en:f3afa704-->
A suavidade limita até onde se pode confiar em um passo de gradiente: em um objetivo $L$-suave, a descida é garantida até $\eta = 2/L$. Em uma função quadrática, o melhor passo fixo contrai o erro por $(\kappa - 1)/(\kappa + 1)$ a cada iteração, forçando a contagem de passos a crescer linearmente com o número de condicionamento $\kappa$, pois a estabilidade é governada pelo modo mais rígido enquanto o progresso é governado pelo mais plano. O momento iguala todos os modos na taxa de contração compartilhada $\sqrt\beta$, e seu fator ajustado $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ reduz a contagem de iterações de $O(\kappa)$ para $O(\sqrt\kappa)$ sem custo extra de gradiente. Em redes neurais, a nitidez sobe até o teto de estabilidade $2/\eta$ do tamanho de passo escolhido, um fenômeno que o modelo quadrático explica apenas em parte. Três questões permanecem em aberto: o que um otimizador pode alcançar quando modela a curvatura diretamente (:numref:`sec_mdl-curvature-methods`), quando se garante que um ponto estacionário é um mínimo global (:numref:`sec_mdl-convexity`) e o que muda quando os gradientes são ruidosos (:numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:2294243a-->
## Exercícios

<!--en:460959d6-->
1. **Direções de descida precondicionadas.** A proposição da :numref:`subsec_mdl-descent-directions` mede o comprimento de uma direção com a norma euclidiana. Escolher uma norma diferente produz uma direção de descida mais íngreme diferente.
    1. Mostre que $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ é uma direção de descida para toda matriz definida positiva $\mathbf{P}$.
    1. Meça o comprimento por $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$. Mostre que o minimizador de $\nabla f(\mathbf{x})^\top \mathbf{d}$ sobre $\|\mathbf{d}\|_{\mathbf{P}} = 1$ é proporcional a $-\mathbf{P}^{-1}\nabla f(\mathbf{x})$ e identifique a matriz $\mathbf{P}$ que recupera a direção de Newton $-\big(\nabla^2 f(\mathbf{x})\big)^{-1}\nabla f(\mathbf{x})$, tema da :numref:`sec_mdl-curvature-methods`. A mudança de variáveis $\mathbf{u} = \mathbf{P}^{1/2}\mathbf{d}$ reduz o problema ao caso euclidiano.
   :exlabel:`ex_mdl-gradient-based-optimization-show-that-is-de`

<!--en:3a1f2474-->
1. [code] **Constantes de suavidade.** A constante de suavidade $L$ da :eqref:`eq_mdl-opt-smoothness` limita a curvatura de $f$ e, para uma perda logística, pode ser calculada diretamente a partir dos dados.
    1. Seja $f$ duas vezes continuamente diferenciável e $L$-suave. Mostre que $\|\nabla^2 f(\mathbf{x})\,\mathbf{v}\| \le L\,\|\mathbf{v}\|$ para todos $\mathbf{x}$ e $\mathbf{v}$, e conclua que todo autovalor da hessiana pertence a $[-L, L]$. Isso estabelece a direção recíproca da equivalência enunciada após a :eqref:`eq_mdl-opt-smoothness`.
    1. Considere

       $$
       f(\mathbf{w}) = \frac1n \sum_{i=1}^n \log\big(1 + \exp(-y_i\, \mathbf{x}_i^\top \mathbf{w})\big) + \frac{\nu}{2}\|\mathbf{w}\|^2
       $$

       com rótulos $y_i = \pm 1$ e $\nu = 0.1$ — a função `loss` que usaremos na célula de dados da :numref:`subsec_mdl-why-not-newton`, em que $\mathbf{x}_i^\top$ é a $i$-ésima linha de $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n = 200$, $d = 5$, com elementos gaussianos padrão independentes). Mostre que $L = \lambda_{\max}(\mathbf{X}^\top \mathbf{X})/(4n) + \nu$ é uma constante de suavidade válida e que a hessiana atinge essa cota em $\mathbf{w} = \mathbf{0}$.
    1. Calcule essa constante $L$ para uma matriz $\mathbf{X}$ de dimensão $200 \times 5$ com elementos gaussianos padrão e rótulos $y_i \in \{\pm 1\}$ sorteados com $P(y_i = 1) = 1/(1 + \exp(-\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}}))$ para $\mathbf{w}_{\mathrm{true}} = (1, -2, 1.5, 0, 2)$. Ela resulta próxima de $0.4$ em cada sorteio; explique o porquê usando $\lambda_{\max}(\mathbf{X}^\top\mathbf{X})/n \approx (1 + \sqrt{d/n})^2$ para elementos gaussianos padrão. Conte de quantos passos $\eta = 0.5$ (o passo de referência) e $\eta = 1/L$ precisam cada um, partindo de $\mathbf{w} = \mathbf{0}$, para atingir $\|\nabla f(\mathbf{w})\| \le 10^{-10}$. Qual é mais rápido, e $\eta = 0.5$ permanece abaixo de $2/L$?
   :exlabel:`ex_mdl-gradient-based-optimization-smoothness-constants`

<!--en:93c3beac-->
1. [code] **Corte na quártica.** Tome $f(x) = \tfrac14 x^4$ e a atualização com corte $x \leftarrow x - \eta \min(1, c/|g|)\, g$ com $g = x^3$.
    1. Mostre que $3x^2 \le 4 + |x|^3$ para todo $x$, com igualdade em $|x| = 2$, de modo que $f$ satisfaz a :eqref:`eq_mdl-opt-relaxed-smoothness` com $L_0 = 4$ e $L_1 = 1$. Mostre também que nenhum $L_0$ funciona com $L_1 = 0$.
    1. Execute a atualização com corte a partir de $x_0 = 3$ com $\eta = 0.3$ e $c = 1$, o passo no qual a iteração sem corte atingiu $6.5 \times 10^{103}$ em seis passos. Quantos passos sofrem corte e quanto cada um deles desloca $x$?
    1. Mostre que a atualização com corte reduz $|x|$ a cada passo, a partir de qualquer ponto inicial $x_0 \neq 0$, sempre que $\eta\, c^{2/3} < 2$. Trate separadamente o caso com corte $|x| > c^{1/3}$ e o caso sem corte. Por que nenhum passo fixo sem corte pode ter essa propriedade?
   :exlabel:`ex_mdl-gradient-based-optimization-relaxed-smoothness`

<!--en:b1602e0b-->
1. **Descida mais íngreme em outras normas.** ● O Problema :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b mede o comprimento por uma norma $\|\cdot\|_{\mathbf{P}}$ induzida por um produto interno. Normas que não provêm de um produto interno produzem direções de descida mais íngreme de forma bem diferente.
    1. Encontre os minimizadores de $\nabla f(\mathbf{x})^\top \mathbf{d}$ sobre $\|\mathbf{d}\|_\infty = 1$ e sobre $\|\mathbf{d}\|_1 = 1$, juntamente com suas inclinações mínimas, e indique quando cada minimizador é único.
    1. Seja o parâmetro uma matriz cujo gradiente $\mathbf{G}$ tem a SVD reduzida $\mathbf{G} = \mathbf{U}\, \mathrm{diag}(\sigma_i)\, \mathbf{V}^\top$, seja a inclinação direcional de $\mathbf{D}$ dada por $\operatorname{tr}(\mathbf{G}^\top \mathbf{D})$ e meça o comprimento pela norma espectral $\|\mathbf{D}\|_2$. Mostre que a inclinação mínima sobre $\|\mathbf{D}\|_2 \le 1$ é $-\sum_i \sigma_i$, atingida em $\mathbf{D} = -\mathbf{U} \mathbf{V}^\top$ — o fator polar que o Muon aplica à sua matriz de momento (:numref:`sec_muon`). Escrever $\operatorname{tr}(\mathbf{G}^\top \mathbf{D}) = \sum_i \sigma_i\, \mathbf{u}_i^\top \mathbf{D}\, \mathbf{v}_i$ é um primeiro passo útil. Essa é a perspectiva de descida mais íngreme de :citet:`Bernstein.Newhouse.2024`.
   :exlabel:`ex_mdl-gradient-based-optimization-steepest-other-norms`

<!--en:a6a20331-->
1. [code] **Bola pesada: a raiz dupla e o fator $k$.** ● Aplique a bola pesada da :eqref:`eq_mdl-opt-heavy-ball` a $f(u) = \tfrac{\lambda}{2} u^2$.
    1. Escreva uma iteração como uma aplicação linear sobre o estado $(u_k, u_{k-1})$ e mostre que o polinômio característico de sua matriz de dimensão $2 \times 2$ é a :eqref:`eq_mdl-opt-hb-char-poly`.
    1. No ajuste da :eqref:`eq_mdl-opt-hb-tuning`, os dois modos extremos têm autovalores duplos $\sqrt{\beta^\star}$ e $-\sqrt{\beta^\star}$. Mostre que a matriz possui então apenas um único autovetor e que a $k$-ésima potência do bloco de Jordan $\left(\begin{smallmatrix}\rho&1\\0&\rho\end{smallmatrix}\right)$ tem o elemento $k\rho^{k-1}$ acima da diagonal.
    1. Com $\|\mathbf{e}_k\| \approx k\rho^k$ e $\log(1/\rho) \approx 2/\sqrt\kappa$, resolva $k = \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$ numericamente para $\epsilon = 10^{-6}$ e $\kappa \in \{10, 100, 1000\}$, e compare $k/\sqrt\kappa$ com os valores $8.5$, $9.3$, $10.0$ da coluna da célula de momento.
    1. Execute a bola pesada da célula de momento em $\kappa = 10^4$ e compare sua contagem de passos com sua previsão. Explique por que a razão $k/\sqrt\kappa$ nunca se estabiliza em uma constante à medida que $\kappa$ cresce.
   :exlabel:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`

<!--en:743268cd-->
1. [code] **Bola pesada além das quadráticas.** ● :citet:`Lessard.Recht.Packard.2016` definem uma função unidimensional por meio de seu gradiente:

   $$
   \nabla f(x) = \begin{cases} 25x, & x < 1, \\ x + 24, & 1 \le x < 2, \\ 25x - 24, & x \ge 2. \end{cases}
   $$

    1. Mostre que $f$ é $\mu$-fortemente convexa com $\mu = 1$ e $L$-suave com $L = 25$.
    1. Execute a bola pesada com o ajuste da :eqref:`eq_mdl-opt-hb-tuning` por $300$ passos a partir de $x_0 = 3.3$ com velocidade inicial nula, e execute o método de Nesterov da :eqref:`eq_mdl-opt-nesterov` com $\eta = 1/L$ e $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ a partir do mesmo ponto inicial, em que $\kappa = L/\mu$. Trace $x_k$ em função de $k$ para ambos os métodos.
    1. Os iterados da bola pesada aproximam-se de um ciclo de período três que visita o trecho $x < 1$ duas vezes e o trecho $x \ge 2$ uma vez. Expresse a atualização da bola pesada através desses trechos como um sistema linear para os três pontos do ciclo, resolva-o e compare sua solução com a simulação.
    1. Repita a execução da bola pesada a partir de uma grade de pontos iniciais em $[-6, 6]$ e informe a fração que converge para o ciclo. Cada trecho de $f$ é uma quadrática com curvatura em $[\mu, L]$; por que a análise por modo por trás da :eqref:`eq_mdl-opt-hb-rate` deixa de se aplicar a $f$?
   :exlabel:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`

<!--en:f6efc0e8-->
1. [code] **Uma cota inferior para métodos de primeira ordem.** ● Este problema deduz a parte $O(1/k^2)$ da cota de :citet:`Nemirovski.Yudin.1983` citada na :numref:`subsec_mdl-momentum-acceleration` (o caso convexo suave), seguindo a construção de :citet:`Nesterov.2018`. Aqui, um método de primeira ordem é qualquer algoritmo cujos iterados satisfaçam $\mathbf{x}_k \in \mathbf{x}_0 + \mathrm{span}\{\nabla f(\mathbf{x}_0), \ldots, \nabla f(\mathbf{x}_{k-1})\}$; tome $\mathbf{x}_0 = \mathbf{0}$. Para $p \le d$, seja $\mathbf{A}_p \in \mathbb{R}^{d \times d}$ nula exceto em seu bloco principal de dimensão $p \times p$, que é tridiagonal com $2$ na diagonal e $-1$ nas duas subdiagonais adjacentes, e defina

   $$
   f_p(\mathbf{x}) = \frac{L}{4} \left( \tfrac12\, \mathbf{x}^\top \mathbf{A}_p\, \mathbf{x} - x_1 \right).
   $$

    1. Mostre que $f_p$ é convexa e $L$-suave.
    1. Mostre que, se $\mathbf{x}$ tem suporte nas primeiras $j$ coordenadas, então $\nabla f_p(\mathbf{x})$ tem suporte nas primeiras $j + 1$. Conclua que o $k$-ésimo iterado de todo método de primeira ordem tem suporte nas primeiras $k$ coordenadas.
    1. Mostre que o minimizador de $f_p$ tem elementos $x_i^\star = 1 - i/(p+1)$ para $i \le p$ e zero além disso, que o valor mínimo é $-\frac{L}{8}\big(1 - \frac{1}{p+1}\big)$ e que $\|\mathbf{x}^\star\|^2 \le (p+1)/3$.
    1. Seja $2k + 1 \le d$. As funções $f_{2k+1}$ e $f_k$ coincidem em todos os vetores com suporte nas primeiras $k$ coordenadas. Use esse fato para mostrar que todo método de primeira ordem aplicado a $f_{2k+1}$ satisfaz, sendo $\mathbf{x}^\star$ o minimizador de $f_{2k+1}$,

       $$
       f_{2k+1}(\mathbf{x}_k) - \min f_{2k+1} \;\ge\; \frac{3L\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{32\,(k+1)^2}.
       $$

       Como a construção exige $d \ge 2k + 1$, a cota governa aproximadamente as primeiras $d/2$ iterações. Em dimensão fixa, execuções longas podem por fim obter desempenho melhor assintoticamente, mas para redes neurais com $d$ na casa dos milhões essa restrição nunca se torna ativa.
    1. Para $k \in \{5, 10, 25, 50, 100, 200, 400\}$, execute $k$ passos de descida de gradiente com $\eta = 1/L$ e da atualização de Nesterov da :eqref:`eq_mdl-opt-nesterov` com $\eta = 1/L$ e $\beta_j = (j-1)/(j+2)$ no passo $j = 1, 2, \ldots$ em $f_{2k+1}$ com $d = 2k + 1$, e divida cada folga de subotimalidade pela cota inferior. Qual razão permanece limitada à medida que $k$ cresce?
   :exlabel:`ex_mdl-gradient-based-optimization-first-order-lower-bound`

<!--en:c7a7842b-->
1. [code] **Limiar da estabilidade com momento.** ●● :citet:`Cohen.Kaur.Li.ea.2021` relatam que, quando se adiciona momento, a nitidez estabiliza-se em um limiar diferente de $2/\eta$.
    1. Use a matriz de iteração do Problema :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`a para mostrar que a bola pesada da :eqref:`eq_mdl-opt-heavy-ball` em $f(x) = \tfrac{\lambda}{2} x^2$ com $0 \le \beta < 1$ converge se e somente se $0 < \eta\lambda < 2 + 2\beta$. Deduza o intervalo de estabilidade correspondente para a atualização de Nesterov da :eqref:`eq_mdl-opt-nesterov`.
    1. Modifique o experimento do limiar da estabilidade da :numref:`subsec_gd-edge-of-stability` para treinar com bola pesada e com a atualização de Nesterov para $\beta \in \{0.25, 0.5\}$, escolhendo para cada execução um tamanho de passo cujo limiar previsto fique entre $5$ e $12$. Acompanhe a nitidez tanto em relação a $2/\eta$ quanto em relação ao seu limiar obtido em (a).
    1. Em qual limiar a nitidez se estabiliza? O que isso implica para escolher $\eta$ a partir de uma nitidez medida na inicialização ao treinar com momento?
   :exlabel:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`

<!--en:5e70b3c6-->
[Discussões](https://d2l.discourse.group/t/36828)

<!--en:5b12aebe-->
Descida de Gradiente e Curvatura<br>**descida mais íngreme · L-suavidade · lema de descida · número de condicionamento · momento da bola pesada e de Nesterov**

<!--en:8adc0246-->
::: {.slide title="Uma Direção de Descida, Três Comprimentos de Passo"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:9d674010-->
Em $f(x, y) = \tfrac12(x^2 + 10y^2)$ a partir de $\mathbf{x}_0 = (2, 1)$ ($f = 7, \nabla f = (2, 10)$), $-\nabla f$ fixa a direção enquanto $\eta$ define o comprimento do passo:

<!--en:f335525c-->
- **Tímido demais ($\eta = 0.01$):** move-se para $(1.98, 0.90)$ com $f = 6.01$ — seguro, porém penosamente lento.

<!--en:54bcab67-->
- **Na medida certa ($\eta = 0.10 = 1/L$):** elimina o modo íngreme em $y$ em um passo ($f = 1.62$), enquanto o modo plano em $x$ avança lentamente a $0.9\times$ por passo.

<!--en:d07795f0-->
- **Agressivo demais ($\eta = 0.25 > 2/L$):** ultrapassa a parede íngreme até $(1.50, -1.50)$ ($f = 12.38$) e diverge.

<!--en:785823e8-->
::: {.slide title="Modelo de Taylor de Primeira Ordem e Direções de Descida"}

<!--en:1558a39d-->
[Descida Mais Íngreme]{.kicker}

<!--en:4ad15dd3-->
Expandindo $f$ em torno de $\mathbf{x}$ ao longo de um vetor unitário $\|\mathbf{d}\| = 1$ para $\eta > 0$ pequeno:

<!--en:b83b23ef-->
- **Semiespaço de descida:** qualquer direção com $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$ reduz $f$ para $\eta > 0$ suficientemente pequeno.

<!--en:0a446eeb-->
- **Otimalidade por Cauchy–Schwarz:** $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|$, atingida de modo único por $\mathbf{d}^\star = -\nabla f(\mathbf{x}) / \|\nabla f(\mathbf{x})\|$.

<!--en:295b0f85-->
::: {.slide title="Comparando Inclinações Direcionais em Passos Finitos"}

<!--en:1558a39d-2-->
[Descida Mais Íngreme]{.kicker}

<!--en:d5a70980-->
Em $f(x, y) = \tfrac12(x^2 + 10y^2)$ no ponto $(2, 1)$, o gradiente negativo normalizado é $(-0.196, -0.981)$ com inclinação direcional $-\|\nabla f\| = -10.198$. Ao longo de um passo curto $\eta = 0.01$, as variações reais da perda acompanham $\eta \nabla f^\top \mathbf{d}$ com erro inferior a $1\%$:

<!--en:03f82dcf-->
A diferenciabilidade por si só garante descida apenas para passos *infinitesimalmente* pequenos. Para certificar um tamanho de passo finito $\eta > 0$, precisamos limitar quão rapidamente o próprio gradiente pode mudar ao longo do passo.

<!--en:134dbb59-->
::: {.slide title="L-Suavidade e o Teto Quadrático Global"}

<!--en:b16fe7c7-->
[Suavidade]{.kicker}

<!--en:622308cc-->
Uma função diferenciável $f$ é **$L$-suave** se seu gradiente é $L$-Lipschitz ($\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$):

<!--en:65229589-->
- **Teste da hessiana:** para funções $C^2$, a $L$-suavidade vale se e somente se todos os autovalores de $\nabla^2 f(\mathbf{x})$ pertencem a $[-L, L]$.

<!--en:fa0b58ec-->
- **Garantia geométrica:** o gráfico de $f$ jamais sobe acima de seu plano tangente por mais do que a parábola isotrópica $\tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$.

<!--en:f63f3e6b-->
::: {.slide title="O Lema de Descida e o Teto de Passo 2/L"}

<!--en:b16fe7c7-2-->
[Suavidade]{.kicker}

<!--en:32fa87b0-->
Substituir a atualização da descida de gradiente $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\mathbf{g}_k$ (em que $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$) no teto quadrático produz o **lema de descida**:

<!--en:52f4830a-->
- **Ganho linear vs. penalidade de curvatura:** a queda de primeira ordem $-\eta\|\mathbf{g}_k\|^2$ domina para $\eta$ pequeno, enquanto a penalidade de curvatura de pior caso $+\tfrac{L}{2}\eta^2\|\mathbf{g}_k\|^2$ cresce quadraticamente em $\eta$.

<!--en:d348b669-->
- **Janela de descida estrita:** o fator $\eta(1 - L\eta/2)$ é estritamente positivo se e somente se $0 < \eta < 2/L$. Em $\eta = 2/L$, o ganho linear e a penalidade de curvatura cancelam-se por completo.

<!--en:f670969c-->
- **Passo ótimo de pior caso:** minimizar o teto quadrático seleciona $\eta = 1/L$, certificando uma redução por passo de pelo menos $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$.

<!--en:3cb4d066-->
::: {.slide title="Visualizando o Teto Quadrático ao Longo de um Passo"}

<!--en:b16fe7c7-3-->
[Suavidade]{.kicker}

<!--en:9803d732-->
Em $f(x,y) = \tfrac12(x^2 + 10y^2)$ a partir de $(2, 1)$, temos $L = 10$ e $\|\mathbf{g}_0\|^2 = 104$:

<!--en:f4683ca5-->
- Em $\eta = 1/L = 0.1$, o teto garante $f \le 1.8$ e o passo atinge $1.62$.

<!--en:91263d23-->
- Acima de $2/L = 0.2$, o teto supera $f(\mathbf{x}_0) = 7$ e, em $\eta = 0.25$, a perda real sobe para $12.375$.

<!--en:d608d0b7-->
::: {.slide title="Encontrando Pontos Estacionários sem Convexidade"}

<!--en:1f829d82-->
[Garantias Não Convexas]{.kicker}

<!--en:1b650644-->
Mesmo em paisagens não convexas, o lema de descida isoladamente impede que a norma do gradiente permaneça grande indefinidamente quando $f$ é limitada inferiormente por $f_{\mathrm{low}}$:

<!--en:f6d74da4-->
- **Soma telescópica das quedas por passo:** em $\eta = 1/L$, rearranje o lema de descida como $\|\mathbf{g}_k\|^2 \le 2L\big(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1})\big)$ e some sobre $k = 0, \ldots, K-1$:
  $$\sum_{k=0}^{K-1} \|\nabla f(\mathbf{x}_k)\|^2 \le 2L\big(f(\mathbf{x}_0) - f(\mathbf{x}_K)\big) \le 2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)$$

<!--en:0f81be53-->
- **Taxa sublinear de estacionariedade:** como o mínimo ao longo de $K$ passos é no máximo a média,
  $$\min_{0 \le k < K} \|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)}{K}$$

<!--en:e7121176-->
Entre os primeiros $K$ iterados, pelo menos um tem norma de gradiente $\|\nabla f(\mathbf{x}_k)\| = O(1/\sqrt{K})$, exigindo apenas $L$-suavidade e uma cota inferior sobre a função objetivo.

<!--en:164aba61-->
::: {.slide title="Por Que a Estacionariedade Não Garante um Mínimo"}

<!--en:4585c242-->
[Armadilhas Não Convexas]{.kicker}

<!--en:877ea37d-->
Sem convexidade, $\nabla f(\mathbf{x}) = \mathbf{0}$ não distingue um mínimo de um ponto de sela:

<!--en:3287f79a-->
- **Armadilha da sela:** $f(x, y) = \tfrac12 x^2 + \cos y$ é limitada inferiormente por $-1$ e é globalmente $1$-suave ($\nabla^2 f = \mathrm{diag}(1, -\cos y)$).

<!--en:da125a4d-->
- **Parada em um passo:** a partir de $(1, 0)$ com $\eta = 1/L = 1$, a descida de gradiente caminha diretamente para $(0, 0)$, onde $\nabla f(0, 0) = \mathbf{0}$.

<!--en:8f60dbb2-->
- **Platô subótimo:** a GD congela permanentemente no ponto de sela $f(0, 0) = +1$, duas unidades acima do mínimo global $f(0, \pi) = -1$.

<!--en:0e41449b-->
- **Um acidente de medida nula:** apenas partidas sobre a reta $y = 0$ terminam ali; de qualquer $y_0 \neq 0$ pequeno, a GD escapa para um mínimo.

<!--en:aa97340c-->
::: {.slide title="Busca Linear por Retrocesso e a Regra de Armijo"}

<!--en:f4b57e7c-->
[Tamanhos de Passo Adaptativos]{.kicker}

<!--en:a65dfbd5-->
Quando $L$ é desconhecida ou varia localmente (por exemplo, $f(x) = \tfrac14 x^4$), a **busca linear por retrocesso** divide ao meio um passo candidato $\eta \leftarrow \eta/2$ até que a condição de Armijo valha ($c \in (0, 1)$):

<!--en:510cf596-->
- **Descida suficiente:** aceita $\eta$ assim que a redução real da perda atinge uma fração $c$ da queda linear de Taylor.

<!--en:3554e19a-->
- **Terminação automática:** garantida assim que $\eta \le 2(1-c)/L_{\mathrm{loc}}$, retornando $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$ sem conhecer $L_{\mathrm{loc}}$.

<!--en:5397076d-->
::: {.slide title="Retrocesso vs. Passo Fixo em uma Tigela Quártica"}

<!--en:f4b57e7c-2-->
[Tamanhos de Passo Adaptativos]{.kicker}

<!--en:9d711c29-->
Em $f(x) = \tfrac14 x^4$ a partir de $x_0 = 3$ com $c = \tfrac12$, a atualização $x \mapsto x(1 - \eta x^2)$ contrai $|x|$ se e somente se $\eta x_0^2 < 2$ ($\eta < 2/9 \approx 0.22$), enquanto a curvatura local em $x_0 = 3$ é $f''(3) = 27$:

<!--en:86185a52-->
Um passo fixo $\eta = 0.3$ (seguro perto da origem) explode para $6.5 \times 10^{103}$ em $6$ passos a partir de $x_0 = 3$. O retrocesso começa em $\eta = 0.031 < 1/27$ e dobra automaticamente $\eta$ à medida que o iterado entra em regiões mais planas perto de zero.

<!--en:46e40197-->
::: {.slide title="O Modelo Quadrático e o Número de Condicionamento"}

<!--en:d5f2d7c0-->
[Geometria Quadrática]{.kicker}

<!--en:2ce7919d-->
Perto de qualquer minimizador local estrito $\mathbf{x}^\star$ com hessiana definida positiva $\mathbf{A} = \nabla^2 f(\mathbf{x}^\star) \succ \mathbf{0}$, transladar $\mathbf{x}^\star$ para a origem fornece o modelo quadrático canônico:

<!--en:c5c1f4de-->
- **Espectro:** $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max} = L$.

<!--en:5d5cf9bd-->
- **Número de condicionamento:** $\kappa = \lambda_{\max} / \lambda_{\min} \ge 1$ mede a razão entre a curvatura mais íngreme e a mais plana ($\kappa = 10$ em nossa tigela suave, $\kappa = 1000$ no exemplo de referência do capítulo).

<!--en:7a6770fd-->
::: {.slide title="Desacoplamento Espectral em Recursões Escalares"}

<!--en:d5f2d7c0-2-->
[Geometria Quadrática]{.kicker}

<!--en:b3282647-->
Como $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$, a descida de gradiente aplica o operador linear $\mathbf{x}_{k+1} = (\mathbf{I} - \eta\mathbf{A})\mathbf{x}_k$. Expandir $\mathbf{x}_k$ na autobase ortonormal de $\mathbf{A}$ com coordenadas $u_i^{(k)}$ desacopla completamente as $d$ variáveis:

<!--en:655459b9-->
- **Teto exato de estabilidade:** todo modo contrai se e somente se $|1 - \eta\lambda_i| < 1$ para todo $i$, o que exige $0 < \eta < 2/\lambda_{\max} = 2/L$. Assim, o limiar suficiente $2/L$ do lema de descida também é *estritamente necessário* em quadráticas.

<!--en:380f7444-->
- **O raio espectral governa a velocidade:** a norma do erro de pior caso decai como $\rho(\eta)^k$, em que $\rho(\eta) = \max_i |1 - \eta\lambda_i| = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$ é determinado pelos dois autovalores extremos.

<!--en:c47d427b-->
::: {.slide title="Varrendo Tamanhos de Passo pelo Limite de Estabilidade"}

<!--en:d5f2d7c0-3-->
[Geometria Quadrática]{.kicker}

<!--en:2d4d976f-->
Em $\mathbf{A} = \mathrm{diag}(1, 10)$ a partir de $\mathbf{x}_0 = (1, 1)$, o teto de estabilidade é $2/\lambda_{\max} = 0.20$:

<!--en:0f2f8d0d-->
- Em $\eta = 0.10 = 1/L$, o modo rígido desaparece em $1$ passo ($1 - 10\eta = 0$), mas o modo lento avança lentamente a $1 - \eta = 0.90$.

<!--en:7acf753a-->
- Em $\eta = 2/11 \approx 0.182$, ambos os modos contraem por $9/11 \approx 0.818$ ($+9/11$ e $-9/11$), reduzindo o erro em $60$ passos em duas ordens de grandeza.

<!--en:e19e9cb5-->
::: {.slide title="O Passo Fixo Ótimo Equilibra os Modos Extremos"}

<!--en:d5f2d7c0-4-->
[Geometria Quadrática]{.kicker}

<!--en:d1d8cfda-->
Como $\lambda \mapsto |1 - \eta\lambda|$ tem forma de V em $[\lambda_{\min}, \lambda_{\max}]$, $\rho(\eta)$ é minimizado ao igualar as magnitudes de contração nas duas extremidades:

<!--en:e2cebd80-->
- **Taxa de contração ótima:**
  $$\rho(\eta^\star) = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$$

<!--en:2f34e9ee-->
- **Complexidade linear de iterações:** atingir $\|\mathbf{x}_k\| \le \epsilon\|\mathbf{x}_0\|$ leva $k \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ passos ($69$ em $\kappa=10$, $6{,}908$ em $\kappa=1000$).

<!--en:db51c521-->
::: {.slide title="Treinamento de Redes Neurais no Limiar da Estabilidade"}

<!--en:1977ae3e-->
[Dinâmica do Aprendizado Profundo]{.kicker}

<!--en:db920d74-->
- **Aguçamento progressivo:** durante a descida de gradiente em lote completo em redes profundas, a nitidez principal da hessiana $\lambda_{\max}(\nabla^2 f(\mathbf{x}_k))$ sobe até atingir o limite de estabilidade $2/\eta$ e oscila em torno dele.

<!--en:87430ab3-->
- **Por que ocorrem picos na perda:** uma vez que $\lambda_{\max} > 2/\eta$, o multiplicador do modo principal $1 - \eta\lambda_{\max} < -1$ oscila com amplitude crescente.

<!--en:995af7ff-->
- **Autoestabilização além das quadráticas:** termos de Taylor de terceira ordem acoplam a oscilação à mudança de curvatura, conduzindo o iterado para regiões mais planas em que $\lambda_{\max} \approx 2/\eta$.

<!--en:d5878e84-->
::: {.slide title="Como a Convexidade Fortalece as Garantias de Convergência"}

<!--en:612a075e-->
[Hierarquia de Taxas]{.kicker}

<!--en:94274138-->
Adicionar hipóteses estruturais sobre $f$ eleva a descida de gradiente ($\eta = 1/L$) da estacionariedade local à otimalidade global e à convergência geométrica:

<!--en:7b13f436-->
| Classe de objetivo | Hipótese matemática | Taxa garantida em $\eta = 1/L$ | Passos para acurácia $\epsilon$ |

<!--en:c1468507-->
| **Suave não convexa** | $\nabla f$ é $L$-Lipschitz, $f \ge f_{\mathrm{low}}$ | $\min_{k < K}\|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L(f_0 - f_{\mathrm{low}})}{K}$ | $O(1/\epsilon^2)$ para $\|\nabla f\| \le \epsilon$ |

<!--en:b5cf2347-->
| **Suave convexa** | $L$-suave e $\nabla^2 f(\mathbf{x}) \succeq \mathbf{0}$ | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | $O(1/\epsilon)$ para $f - f^\star \le \epsilon$ |

<!--en:71e414ea-->
| **Fortemente convexa** | $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$ ($\kappa = L/\mu$) | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | $O(\kappa \log(1/\epsilon))$ |

<!--en:8e11488b-->
| **Quadrática em $\eta^\star$** | $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, $\eta^\star = \frac{2}{\mu + L}$ | $f(\mathbf{x}_k) - f^\star \le \bigl(\frac{\kappa - 1}{\kappa + 1}\bigr)^{2k}(f_0 - f^\star)$ | $\approx \frac{\kappa}{4}\log(1/\epsilon)$ para $f - f^\star$ |

<!--en:b81f2fe0-->
::: {.slide title="Momento da Bola Pesada: Velocidade com Memória"}

<!--en:331a968b-->
[Momento]{.kicker}

<!--en:e24ed384-->
A descida de gradiente leva $O(\kappa)$ passos porque um passo sem memória não consegue amortecer oscilações íngremes sem estagnar nas direções planas. O **momento da bola pesada** de Polyak mantém uma velocidade exponencialmente ponderada $\mathbf{v}_k$ e atualiza $\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1}$:

<!--en:faff339e-->
- **Recorrência de dois passos:** eliminar $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$ resulta em $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla f(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$.

<!--en:48d9cbf3-->
- **Ação dupla:** gradientes opostos nas paredes íngremes se cancelam; gradientes alinhados no fundo plano acumulam velocidade.

<!--en:87de0bb8-->
::: {.slide title="Polinômio Característico de um Modo com Momento"}

<!--en:e4b5ea71-->
[Análise de Momento]{.kicker}

<!--en:918df085-->
Na autobase de uma quadrática $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, cada modo $u_k$ com autovalor $\lambda$ obedece à recorrência linear de segunda ordem $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$. Substituir $u_k = z^k$ produz a equação característica:

<!--en:7c0f438d-->
- **Regime de raízes complexas conjugadas:** o discriminante $(1 + \beta - \eta\lambda)^2 - 4\beta$ é não positivo sempre que:
  $$(1 - \sqrt{\beta})^2 \le \eta\lambda \le (1 + \sqrt{\beta})^2$$

<!--en:0d95b1e5-->
- **Módulo igualado das raízes:** quando as raízes $z, \bar{z}$ são complexas conjugadas, seu produto é o termo constante $z\bar{z} = |z|^2 = \beta$, logo **ambas as raízes têm módulo $|z| = \sqrt{\beta}$ independentemente de $\lambda$**.

<!--en:fbc84172-->
- **Raízes duplas nas extremidades:** nas duas fronteiras $\eta\lambda = (1 \pm \sqrt{\beta})^2$, uma raiz real repetida $z = \pm\sqrt{\beta}$ introduz um pré-fator linear $|u_k| \le C\,k\,\beta^{k/2}$.

<!--en:276c8073-->
::: {.slide title="Ajuste Ótimo da Bola Pesada e a Lei de √κ"}

<!--en:e4b5ea71-2-->
[Análise de Momento]{.kicker}

<!--en:532cab75-->
Posicionar os autovalores extremos $\lambda_{\min}$ e $\lambda_{\max}$ exatamente nas extremidades do intervalo de raízes complexas, $\eta\lambda_{\min} = (1 - \sqrt{\beta})^2$ e $\eta\lambda_{\max} = (1 + \sqrt{\beta})^2$, leva todos os modos para o círculo de raio $\sqrt{\beta^\star}$ com tamanho de passo $\eta_{\mathrm{HB}} = 4 / (\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}})^2$:

<!--en:f57e51b6-->
- **Taxa de contração acelerada:** cada modo contrai à taxa
  $$\rho_{\mathrm{HB}} = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$$

<!--en:ffa67498-->
- **Aceleração:** a complexidade de iterações cai de $O(\kappa\log\tfrac{1}{\epsilon})$ para $O(\sqrt{\kappa}\log\tfrac{1}{\epsilon})$.

<!--en:7b77af16-->
::: {.slide title="Aceleração de Nesterov e Garantias Globais"}

<!--en:fbc4ca8c-->
[Métodos Acelerados]{.kicker}

<!--en:9d86986d-->
O **gradiente acelerado de Nesterov** avalia $\nabla f$ no ponto antecipado $\tilde{\mathbf{x}}_k = \mathbf{x}_k + \beta\mathbf{v}_k$:

<!--en:52deeb4f-->
- **Frenagem antecipada:** se o momento leva o iterado encosta acima, $\nabla f(\tilde{\mathbf{x}}_k)$ aponta para trás e freia *antes* de ultrapassar o mínimo.

<!--en:6fbfbee4-->
- **Taxas ótimas minimax:** atinge $O(\sqrt{\kappa}\log(1/\epsilon))$ globalmente em todos os objetivos $L$-suaves e $\mu$-fortemente convexos e $O(1/k^2)$ em objetivos convexos suaves (igualando a cota inferior de Nemirovski–Yudin).

<!--en:9f8aa561-->
::: {.slide title="Avaliando o Escalonamento de Iterações em Função de κ"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:58a88bb3-->
Medir o número exato de iterações necessárias para atingir $\|\mathbf{x}_k\| \le 10^{-6}\|\mathbf{x}_0\|$ em $\mathrm{diag}(1, \kappa)$ a partir de $(1, 1)$ confirma as leis de escalonamento linear em $\kappa$ vs. $\sqrt{\kappa}$:

<!--en:68e0af14-->
- **Descida de gradiente** permanece cravada em $k/\kappa \approx 6.9$ ($6{,}908$ passos em $\kappa = 1000$).

<!--en:349bfd98-->
- **Bola pesada** termina em $315$ passos em $\kappa = 1000$; sua razão $k/\sqrt{\kappa}$ deriva suavemente ($8.5$ $\to$ $10.0$) devido ao pré-fator de raiz dupla do bloco de Jordan $k\rho_{\mathrm{HB}}^k$, concordando com $k \approx \frac{\sqrt{\kappa}}{2}(\log 10^6 + \log k)$.

<!--en:feabfc93-->
::: {.slide title="Teste de Conceitos: Tamanhos de Passo e Taxas com Momento"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:500bb39c-->
Considere o objetivo quadrático $f(x_1, x_2) = \tfrac12(x_1^2 + 100\,x_2^2)$ com autovalores $\lambda_{\min} = 1$, $\lambda_{\max} = 100$ ($\kappa = 100$):

<!--en:afa3b209-->
1. Qual é a maior taxa de aprendizado estável para a descida de gradiente, o passo fixo ótimo $\eta^\star$ e o fator de contração por passo $\rho(\eta^\star)$?

<!--en:3abbe8ed-->
2. Aproximadamente quantos passos de descida de gradiente são necessários para reduzir $\|\mathbf{x}_k\|$ por $10^{-6}$?

<!--en:78cc9e20-->
3. Que fator de contração $\rho_{\mathrm{HB}}$ o momento da bola pesada ajustado atinge, e aproximadamente de quantos passos ele precisa (incluindo o termo logarítmico de raiz dupla)?

<!--en:fa08144f-->
**Respostas:** **(1)** Teto de estabilidade: $2/L = 0.02$. Passo ótimo: $\eta^\star = 2/(1 + 100) = 2/101 \approx 0.0198$. Fator de contração: $\rho(\eta^\star) = 99/101 \approx 0.9802$. **(2)** $\log(10^6)/\log(101/99) \approx \frac{100}{2}\ln(10^6) \approx 691$ passos. **(3)** Com $\sqrt{\kappa} = 10$, $\rho_{\mathrm{HB}} = (10 - 1)/(10 + 1) = 9/11 \approx 0.818$. O decaimento geométrico puro prevê $69$ passos, e o fator de raiz dupla $k\rho_{\mathrm{HB}}^k$ acrescenta $\frac{\sqrt{\kappa}}{2}\ln k \approx 24$ passos, concordando com os $93$ passos medidos.

<!--en:fdd970e4-->
::: {.slide title="Resumo: Métodos de Primeira Ordem e Curvatura"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:96a945e3-->
| Método / conceito | Regra do passo / fórmula | Contração / garantia | Conclusão central |

<!--en:0a0b4b5e-->
| **Lema de descida** | $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$, $0 < \eta < 2/L$ | $\Delta f \le -\eta(1 - L\eta/2)\|\mathbf{g}_k\|^2$ | A curvatura mais íngreme $L$ limita o passo seguro a $2/L$ |

<!--en:af29671f-->
| **Busca por retrocesso (Armijo)** | Reduz $\eta$ pela metade até $f(\mathbf{x} - \eta\mathbf{g}) \le f(\mathbf{x}) - c\eta\|\mathbf{g}\|^2$ | Encontra $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$ | Adapta-se à curvatura local sem conhecer $L$ |

<!--en:afbea15c-->
| **GD com passo fixo ótimo** | $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$ | $\rho_{\mathrm{GD}} = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$ | A contagem de iterações escala linearmente com $\kappa = L/\mu$ |

<!--en:e05fbbf9-->
| **Momento da bola pesada** | $\mathbf{v}_{k+1} = \beta^\star\mathbf{v}_k - \eta_{\mathrm{HB}}\mathbf{g}_k$ | $\rho_{\mathrm{HB}} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$ | Raízes complexas igualam todos os modos no módulo $\sqrt{\beta^\star}$ |

<!--en:f12bf86d-->
| **Antecipação de Nesterov** | $\mathbf{v}_{k+1} = \beta\mathbf{v}_k - \frac{1}{L}\nabla f(\mathbf{x}_k + \beta\mathbf{v}_k)$ | $\rho_{\mathrm{NAG}} = 1 - \frac{1}{\sqrt{\kappa}}$ ($O(1/k^2)$ se $\mu=0$) | Atinge a taxa ótima $O(\sqrt{\kappa})$ globalmente além das quadráticas |

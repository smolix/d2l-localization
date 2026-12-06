<!--en:9cff79a7-->
# Cálculo e Diferenciação Automática

<!--en:dd6404e4-->
Ao longo deste livro, treinar uma rede neural segue o mesmo ritmo: avaliar uma perda, pedir seu gradiente ao framework e deslocar cada peso um pequeno passo ladeira abaixo. Apoiamo-nos nesse laço sem parar para fazer duas perguntas naturais sobre como ele funciona. Primeiro, suponha que uma execução de treinamento subitamente divirja depois que dobramos a taxa de aprendizado. O gradiente em si continua correto, mas o passo nos levou além da pequena vizinhança na qual uma inclinação local prevê a perda com confiabilidade. Até onde essa aproximação linear é confiável? Segundo, repare quão notavelmente barato é o gradiente. Estimar cada inclinação perturbando 100 milhões de pesos um por vez exigiria 100 milhões de passagens diretas; ainda assim, uma única chamada reversa retorna todas elas por aproximadamente o custo de poucas passagens diretas. Como isso é possível?

<!--en:5fec5b3b-->
Ambas as questões pertencem ao cálculo, área nascida no século XVII quando Newton e Leibniz perguntaram como medir a variação contínua e como somar infinitas partes minúsculas. Suas duas ferramentas, a derivada e a integral, revelam-se inversas uma da outra. No aprendizado profundo, a derivada fornece o melhor modelo linear de uma superfície de perda perto dos pesos atuais e, além do próprio valor da perda, é a única informação que um otimizador jamais enxerga. A integral entra em cena assim que dados ou pesos são aleatórios: uma probabilidade ou uma perda esperada é uma área sob uma curva, e métodos como gradientes de política (:numref:`sec_policygradient`) precisam diferenciar essa integral em relação à própria distribuição da qual amostram.

<!--en:5fa04170-->
Mais cedo no livro, enunciamos as regras básicas de diferenciação (:numref:`sec_calculus`) e tratamos a diferenciação automática como uma ferramenta pronta (:numref:`sec_autograd`). Os capítulos principais não exigem nada além disso, de modo que este capítulo do apêndice é leitura opcional para quem deseja entender por que esse maquinário funciona e de onde vêm suas garantias. Três resultados fazem a maior parte do trabalho pesado: o lema da descida, que converte uma cota sobre a curvatura na regra de tamanho seguro de passo citada na :numref:`sec_gd`; a regra da cadeia escrita como um produto de jacobianas, que se torna muito mais barata quando multiplicada da perda para trás, originando a retropropagação (:numref:`sec_backprop`); e os dois estimadores complementares para o gradiente de uma esperança, que equilibram generalidade e variância.

<!--en:5d924947-->
O capítulo desenvolve-se em três partes. Primeiro construímos aproximações lineares e quadráticas de uma função, em uma variável (:numref:`sec_mdl-single_variable_calculus`) e depois em várias (:numref:`sec_mdl-multivariable_calculus`), para limitar tamanhos seguros de passo e distinguir um mínimo de um ponto de sela. Em seguida, acompanhamos a regra da cadeia desde uma soma sobre caminhos em um grafo computacional (:numref:`sec_mdl-chain-rule-graphs`) até produtos de jacobianas de camadas (:numref:`sec_mdl-matrix-calculus`) e, por fim, até os algoritmos que os multiplicam automaticamente (:numref:`sec_mdl-matrix-calculus-autodiff`). A parte final introduz a integração (:numref:`sec_mdl-integral_calculus`) e une amostragem e diferenciação para estimar gradientes de esperanças (:numref:`sec_mdl-expectation-gradients`).

<!--en:7d2d7fbb-->
Se você já tem familiaridade com cálculo introdutório, fique à vontade para passar rapidamente pelas páginas iniciais de revisão que abrem várias seções. Omitimos o cálculo vetorial além do gradiente (como divergente e o teorema de Stokes), bem como a teoria da medida; para equações diferenciais, veja o :numref:`chap_mdl-dynamics`.

<!--en:fe9487c3-->
Cálculo e Diferenciação Automática: De Modelos Locais à Retropropagação<br>**aproximações de Taylor · lema da descida · gradientes e hessianas · grafos computacionais · cálculo matricial · autodiff · gradientes de esperanças**

<!--en:e98fefaa-->
::: {.slide title="Duas Perguntas Centrais por Trás de Cada Passo de Treinamento"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:138c191a-->
- **1. Até onde uma inclinação local é confiável?** o gradiente $\nabla\ell(\mathbf{w})$ é um modelo linear de primeira ordem; a rapidez com que a curvatura afasta a perda determina quais taxas de aprendizado $\eta$ são seguras.

<!--en:5a2f8c69-->
- **2. Por que o gradiente de $10^8$ pesos é tão barato?** perturbar $10^8$ pesos um a um levaria ~12 dias, enquanto uma única passagem reversa retorna todas as $10^8$ derivadas parciais exatas em ~30 ms.

<!--en:8b9709e9-->
::: {.slide title="Três Pilares que Sustentam o Cálculo no Aprendizado Profundo"}

<!--en:445a79e0-->
[Princípios Unificadores]{.kicker}

<!--en:0896dab4-->
- **Pilar 1: o lema da descida (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}):** o resto de Lagrange de Taylor converte uma cota de curvatura $|f''| \le L$ em tamanhos seguros de passo $0 < \eta < 2/L$ ($\eta^\star = 1/L$).

<!--en:809fe1e1-->
- **Pilar 2: produtos de jacobianas em modo reverso (§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}):** associar $((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1})\cdots\mathbf{J}_1$ da saída para trás calcula todos os gradientes em $O(1)$ varreduras.

<!--en:3893726c-->
- **Pilar 3: diferenciando esperanças (§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}):** função escore (REINFORCE) vs. reparametrização por trajetória trocam generalidade por menor variância de Monte Carlo.

<!--en:45784cea-->
::: {.slide title="Roteiro do Capítulo §{num:chap_mdl-calculus}: De Fatias 1D à Amostragem"}

<!--en:b514d0e1-->
[Progressão Estrutural]{.kicker}

<!--en:e8b513fb-->
- **Parte I: modelos locais (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}):** polinômios de Taylor, restos de Lagrange, lema da descida, gradientes $\nabla f \perp$ conjuntos de nível e hessianas simétricas $\mathbf{H}_f$.

<!--en:acfcff02-->
- **Parte II: regra da cadeia e autodiff (§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}):** somas sobre caminhos em DAGs, método diferencial $df = \langle \nabla f, d\mathbf{X}\rangle$, números duais, fita de Wengert, checkpointing $2\sqrt{T}$, HVPs e diferenciação implícita.

<!--en:dafbee57-->
- **Parte III: integrais e esperanças (§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}):** somas de Riemann, TFC, Fubini, $|\det\mathbf{J}_{\boldsymbol{\phi}}|$ em fluxos, regra de Leibniz, REINFORCE e gradientes por trajetória.

<!--en:742191d0-->
::: {.slide title="Benchmarks Correntes que Ancoram Cada Seção"}

<!--en:a077b1cf-->
[Fio Condutor Pedagógico]{.kicker}

<!--en:7f1efce0-->
- **Modelos locais e matriciais (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-matrix-calculus}):** perda logística $\ell(w) = \log(1+e^{-w})$ ($L = 1/4$), log-soma-exp em $(0, \log 2)$ ($\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$), DAG inteiro de 4 entradas ($\bar{w} = 73{,}472$) e MLP ReLU 2-2-1.

<!--en:d70237ab-->
- **Autodiff e cálculo estocástico (§§{sec_mdl-matrix-calculus-autodiff}–§{num:sec_mdl-expectation-gradients}):** motores `Dual`/`Var` do zero ($802$ vs. $80{,}200$ operações), integral gaussiana polar $\sqrt{2\pi}$ e variância de $\mathbb{E}[X^2]$ ($\sigma = 2.0$ vs. $7.18$).

<!--en:c74ef8f3-->
::: {.slide title="Como Navegar pelo Capítulo §{num:chap_mdl-calculus}"}

<!--en:123f19cf-->
[Guia de Estudo]{.kicker}

<!--en:8c69f975-->
- **Se você já domina cálculo introdutório:** passe rapidamente pela tabela de derivação na §{sec_mdl-single_variable_calculus} e pela revisão de somas de Riemann / primitivas na §{sec_mdl-integral_calculus}, e vá direto ao **teorema do valor médio, resto de Lagrange e lema da descida** (§{sec_mdl-single_variable_calculus}) e à **mudança de variáveis em $\mathbb{R}^n$** (§{sec_mdl-integral_calculus}).

<!--en:deb5217b-->
- **Essencial para teoria e deduções em aprendizado profundo:** domine o **método diferencial** $df = \langle \nabla f, d\mathbf{X}\rangle$ e a regra cíclica do traço na §{sec_mdl-matrix-calculus} — ele substitui tabelas de derivadas matriciais com centenas de fórmulas e evita bugs silenciosos de transposição em matrizes quadradas.

<!--en:8f5ffabd-->
- **Essencial para sistemas e ML moderno:** estude a **§{sec_mdl-matrix-calculus-autodiff} (Diferenciação Automática)** para entender por que o modo reverso custa ~3 passagens diretas, como o checkpointing de ativações reduz a memória de $O(T)$ para $2\sqrt{T}$, como o modo direto sobre reverso calcula $\mathbf{H}\mathbf{v}$ sem uma hessiana de 4 TB, e a **§{sec_mdl-expectation-gradients}** para a variância de gradientes de Monte Carlo.

<!--en:e680ad79-->
**A seguir (§{sec_mdl-single_variable_calculus} Cálculo de Uma Variável):** como a primeira e a segunda derivada constroem modelos locais lineares e quadráticos, limitam o erro de aproximação e certificam tamanhos seguros de passo para a descida de gradiente.

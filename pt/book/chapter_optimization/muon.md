<!--en:ec4f9b5c-->
# Muon

<!--en:2de61e91-->
Todos os otimizadores examinados até aqui (SGD, momento e AdamW) tratam os parâmetros de uma rede neural como um vetor plano não estruturado. Até mesmo o AdamW mantém duas médias escalares $(m_{t,ij}, v_{t,ij})$ independentemente para cada elemento $W_{ij}$ de uma matriz de pesos $\mathbf{W}$: se os elementos de $\mathbf{W}$ fossem permutados arbitrariamente, o AdamW daria exatamente os mesmos passos.

<!--en:5e701ddc-->
Contudo, mais de $80\%$ dos parâmetros em um Transformer residem em matrizes ocultas bidimensionais de projeção $\mathbf{W} \in \mathbb{R}^{m \times n}$ que atuam como operadores lineares mapeando ativações de camada $\mathbf{x} \in \mathbb{R}^n$ em $\mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$. Qual é a direção de descida mais íngreme para uma matriz de pesos *vista como um operador linear*?

<!--en:fa3eee24-->
Como destacam :citet:`Bernstein.Newhouse.2024`, a descida mais íngreme é definida em relação à norma escolhida para limitar o passo de atualização. Medir o passo na norma euclidiana ($\ell_2$) produz a direção do gradiente bruto do SGD; medi-lo na norma de caixa por coordenada $\ell_\infty$ produz a descida pelo sinal, o limite sem memória do Adam. Se, em vez disso, limitarmos a variação máxima que uma atualização $\Delta\mathbf{W}$ pode induzir na saída da camada $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$, isto é, a **norma espectral** $\|\Delta\mathbf{W}\|_2$, a direção de descida mais íngreme substitui todo valor singular não nulo da matriz de gradiente por $1$, resultando no **gradiente ortogonalizado** $\mathbf{U}\mathbf{V}^\top$.

<!--en:7de100ae-->
Calcular uma decomposição em valores singulares (SVD) exata a cada passo é lento demais em GPUs, mas um polinômio matricial ímpar de cinco passos (**iteração de Newton–Schulz**) aproxima $\mathbf{U}\mathbf{V}^\top$ usando apenas multiplicações de matrizes. Aplicado a buffers de momento de Nesterov sobre matrizes ocultas 2D de pesos (deixando embeddings, parâmetros 1D e a cabeça de saída a cargo do AdamW), isso dá origem ao **Muon** (*momento ortogonalizado por Newton–Schulz*, :citet:`Jordan.Jin.Boza.ea.2024`). Nesta seção, deduzimos a descida mais íngreme sobre as bolas das normas euclidiana, $\ell_\infty$ e espectral, analisamos a iteração quíntica ajustada de Newton–Schulz, implementamos do zero o otimizador híbrido Muon+AdamW e o avaliamos frente ao AdamW em `TinyLM`.

<!--en:d6c2575c-->
## Normas e Descida Mais Íngreme

<!--en:0db74f83-->
### Descida Mais Íngreme em uma Bola Normada

<!--en:abd395cc-->
Dada a expansão de Taylor de primeira ordem $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle \mathbf{g}, \mathbf{d} \rangle$ com gradiente $\mathbf{g} = \nabla f(\mathbf{x})$, o passo de descida mais íngreme de raio $\eta > 0$ sob uma norma $\|\cdot\|$ resolve

<!--en:a2e52008-->
Diferentes geometrias de norma produzem direções de atualização fundamentalmente distintas :cite:`Bernstein.Newhouse.2024` (:numref:`fig_opt_norm_balls` e :numref:`tab_muon_norms`):

<!--en:ec32b180-->
1. **Bola euclidiana ($\|\mathbf{d}\|_2 \le \eta$):** por Cauchy–Schwarz, o minimizador alinha-se ao gradiente negativo, $\mathbf{d}^\star = -\eta\,\mathbf{g}/\|\mathbf{g}\|_2$, reduzindo o objetivo linearizado em $\eta\|\mathbf{g}\|_2$ (a direção do SGD).

<!--en:f5ff7920-->
2. **Caixa de coordenadas ($\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$):** minimizar $\sum_i g_i d_i$ sujeito a $|d_i| \le \eta$ empurra cada coordenada até sua fronteira, $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$, reduzindo o objetivo linearizado pela norma dual $\ell_1$, $\eta\|\mathbf{g}\|_1$. Esta é a descida pelo sinal, o limite sem memória ($\beta_1 = \beta_2 = 0$) do Adam (:numref:`sec_adam`).

<!--en:857bbe50-->
### Matrizes e a Norma Espectral

<!--en:979843e1-->
Para uma matriz oculta de pesos $\mathbf{W} \in \mathbb{R}^{m \times n}$ que leva $\mathbf{x} \mapsto \mathbf{W}\mathbf{x}$, uma perturbação $\Delta\mathbf{W}$ desloca a saída por $\|\Delta\mathbf{W}\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2 \|\mathbf{x}\|_2$, em que $\|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$ é a **norma espectral** (norma de operador, :numref:`subsec_lin-alg-eigenvalues`). Seja a decomposição em valores singulares reduzida (:numref:`sec_mdl-svd-low-rank`) da matriz de gradiente $\mathbf{G} \in \mathbb{R}^{m \times n}$ dada por

<!--en:f0bd4b85-->
em que $\mathbf{U} \in \mathbb{R}^{m \times r}$ e $\mathbf{V} \in \mathbb{R}^{n \times r}$ têm colunas ortonormais e $\sigma_1 \ge \cdots \ge \sigma_r > 0$. Observe que a norma de Frobenius $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ (a norma euclidiana da matriz achatada) pode exceder a norma espectral $\sigma_1$ em até $\sqrt{\min(m, n)}$ quando os valores singulares são comparáveis.

<!--en:976b8dc3-->
Resolver a :eqref:`eq_muon-ball` sob a restrição de norma espectral $\|\Delta\mathbf{W}\|_2 \le \eta$ produz o **gradiente ortogonalizado**:

<!--en:67bdc3a1-->
que iguala a $1$ todo valor singular não nulo de $\mathbf{G}$. A demonstração é imediata: para qualquer $\mathbf{A}$ com $\|\mathbf{A}\|_2 \le 1$, a invariância cíclica do traço fornece

<!--en:a8bc9ce4-->
pois $\|(\mathbf{U}^\top \mathbf{A} \mathbf{V})\|_2 \le \|\mathbf{A}\|_2 \le 1$ implica $|(\mathbf{U}^\top \mathbf{A} \mathbf{V})_{ii}| \le 1$ (Exercício :exref:`ex_muon-diagonal-entry`). Definir $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$ faz $\mathbf{U}^\top\mathbf{A}\mathbf{V} = -\mathbf{I}_r$, atingindo o mínimo $-\eta\sum_i \sigma_i = -\eta\|\mathbf{G}\|_*$ (a **norma nuclear** dual).

<!--en:85910aca-->
![Direções de descida mais íngreme sob três bolas normadas: euclidiana $\ell_2$ (direção do gradiente), caixa de coordenadas $\ell_\infty$ (descida pelo sinal) e norma espectral $\|\cdot\|_2$ (gradiente ortogonalizado $\mathbf{U}\mathbf{V}^{\top}$, no qual todo valor singular ativo vale $1$).](../img/mdl-opt-norm-balls.svg)

<!--en:25b7a7e1-->
Enquanto o Adam equaliza magnitudes de atualização nos *elementos individuais da matriz* (o que ainda pode colapsar em uma direção de posto $1$, já que $\operatorname{sign}\!\begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix} = \begin{bmatrix}1 & 1\\ 1 & 1\end{bmatrix}$ tem valores singulares $2$ e $0$), a descida espectral mais íngreme $-\eta\mathbf{U}\mathbf{V}^\top$ avança com o mesmo tamanho de passo $\eta$ ao longo de todas as direções singulares ativas $(\mathbf{u}_i, \mathbf{v}_i)$ do gradiente. A :numref:`fig_opt_muon_spectrum` mostra o efeito disso sobre o espectro: um gradiente dominado por poucas direções transforma-se em uma atualização que atribui peso igual a todas elas.

<!--en:289952b7-->
![Valores singulares de uma matriz de gradiente $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ em relação ao maior, $\sigma_i/\sigma_1$ (esquerda), e de sua ortogonalização $\mathbf{U}\mathbf{V}^\top$ (direita). A ortogonalização preserva os vetores singulares e define todo valor singular não nulo como $1$, de modo que a atualização avança $\eta$ ao longo de cada um deles.](../img/mdl-opt-muon-spectrum.svg)

<!--en:16789a4c-->
:Descida mais íngreme sob três geometrias de norma.

<!--en:6558932e-->
| Bola normada na atualização | Direção mais íngreme | Redução linearizada (norma dual) | Grupo adequado de parâmetros |

<!--en:db71bc3b-->
| Euclidiana ($\|\mathbf{d}\|_2 \leq \eta$) | $-\eta\, \mathbf{g} / \|\mathbf{g}\|_2$ | $\eta\, \|\mathbf{g}\|_2$ | Vetor não estruturado (SGD) |

<!--en:82087f1e-->
| Caixa de coordenadas ($\|\mathbf{d}\|_\infty \leq \eta$) | $-\eta\, \mathrm{sign}(\mathbf{g})$ | $\eta\, \|\mathbf{g}\|_1$ | Coordenadas heterogêneas / embeddings (AdamW) |

<!--en:312654d2-->
| Espectral ($\|\Delta \mathbf{W}\|_2 \leq \eta$) | $-\eta\, \mathbf{U}\mathbf{V}^\top$ | $\eta \|\mathbf{G}\|_* = \eta \sum_i \sigma_i$ | Matrizes ocultas densas 2D de pesos (Muon) |

<!--en:8733ed8a-->
### Conexão com Pré-condicionadores Matriciais (Shampoo) e Particionamento de Parâmetros

<!--en:1a572e43-->
O gradiente ortogonalizado $\mathbf{U}\mathbf{V}^\top$ também surge como o limite sem memória do pré-condicionamento matricial fatorado por Kronecker. O **Shampoo** :cite:`Gupta.Koren.Singer.2018` acumula matrizes de Gram esquerda e direita $\mathbf{L}_t = \sum_{s \le t} \mathbf{G}_s \mathbf{G}_s^\top$ e $\mathbf{R}_t = \sum_{s \le t} \mathbf{G}_s^\top \mathbf{G}_s$ e pré-condiciona o gradiente via $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$. Avaliado em um único gradiente $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ sem acumulação histórica, os valores singulares cancelam-se identicamente:

<!--en:e600834e-->
Ao aplicar a ortogonalização a um buffer padrão de momento de primeira ordem em vez de armazenar e inverter $\mathbf{L}_t$ e $\mathbf{R}_t$, o Muon captura o pré-condicionamento matricial completo com apenas um único buffer de momento por matriz (:numref:`subsec_mdl-preconditioning-ladder`).

<!--en:7e131a93-->
Como a geometria da norma espectral aplica-se especificamente a transformações lineares densas entre espaços de ativação, o Muon é aplicado **apenas às matrizes ocultas 2D de pesos** (pesos `qkv`/`proj` da atenção e pesos do MLP). Tabelas de embeddings (que realizam buscas de linhas *one-hot*), vieses 1D e escalas de LayerNorm, além da cabeça final de leitura do vocabulário, são otimizados com o AdamW :cite:`Jordan.Jin.Boza.ea.2024`.

<!--en:adae62e2-->
## Ortogonalização por Newton–Schulz

<!--en:4fd247fa-->
Calcular $\mathbf{U}\mathbf{V}^\top$ via uma SVD explícita é proibitivamente lento durante o treinamento. Em vez disso, observe que qualquer **polinômio matricial ímpar** atua independentemente sobre os valores singulares de $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ enquanto preserva seus vetores singulares:

<!--en:2c498b6f-->
visto que $\mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$. Normalizar $\mathbf{X} \leftarrow \mathbf{X} / \|\mathbf{X}\|_F$ antes garante que todos os valores singulares pertençam a $[0, 1]$. Iterar um polinômio escalar ímpar $p(x)$ que leva $(0, 1]$ para perto de $1$ (**iteração de Newton–Schulz**, :numref:`subsec_mdl-orthogonalized-updates`) ortogonaliza, portanto, $\mathbf{X}$ usando apenas multiplicações rápidas de matrizes.

<!--en:2a0774f7-->
Em vez da cúbica clássica $p(x) = \frac{3}{2}x - \frac{1}{2}x^3$ (cuja pequena inclinação $p'(0) = 1.5$ eleva valores singulares pequenos devagar demais em $5$ passos), :citet:`Jordan.Jin.Boza.ea.2024` empregam um polinômio quíntico ajustado com inclinação inicial acentuada $p'(0) = 3.4445$:

<!--en:328dcff1-->
Como mostrado na :numref:`fig_opt_ns_maps`, cinco composições da :eqref:`eq_muon-quintic` elevam todo valor singular em $[0.01, 1]$ para a estreita faixa $[0.68, 1.13]$ (e todo valor singular acima de $0.0015$ até pelo menos $0.68$), trocando a convergência assintótica exata para $1$ por uma inflação rápida em $5$ passos das pequenas direções singulares.

<!--en:1afde417-->
![Polinômios de Newton–Schulz atuando sobre valores singulares. Esquerda: aplicação única da cúbica clássica vs. a quíntica ajustada da :eqref:`eq_muon-quintic`. Direita: cinco iterações compostas sobre $[10^{-3}, 1]$ (ao lado da variante multipolinomial Polar Express :cite:`Amsel.Persson.Musco.ea.2026`).](../img/mdl-opt-ns-maps.svg)

<!--en:252a0f4f-->
Para uma matriz $m \times n$ ($m \le n$) e tamanho de lote em tokens $B$, cinco iterações de Newton–Schulz custam $5(4m^2n + 2m^3)$ FLOPs, contra $6mnB$ FLOPs das passagens direta e reversa — um sobrecusto de $\sim 5m/B$ ($<1\%$ em tamanhos de lote de produção $B \sim 5 \times 10^5$, e $\sim 12\%$ em `TinyLM` com $B = 4{,}096$). Aplicar `newton_schulz` a uma matriz gaussiana $96 \times 64$ ilustra como as iterações comprimem o espectro de valores singulares: em $[0.68, 1.20]$ após $k = 3$ e em $[0.68, 1.13]$ após $k = 5$:

<!--en:10a6c2b9-->
Nos gradientes reais de uma rede, dois detalhes jogam a favor do Muon: primeiro, o Muon ortogonaliza o buffer de momento de Nesterov $\mathbf{G}_t + \beta\mathbf{M}_t$ (com média sobre $\sim 1/(1-\beta) = 20$ passos em $\beta = 0.95$) em vez de um gradiente ruidoso de um único lote; segundo, qualquer valor singular abaixo de $0.15\%$ da norma de Frobenius (em que $3.4445^5 \approx 485$ não basta para alcançar $0.68$) é amplificado linearmente em vez de ser empurrado até $1$, amortecendo naturalmente direções de puro ruído no final do espectro.

<!--en:c8b784e4-->
## Muon do Zero

<!--en:64a6cdef-->
### A Atualização e o Alinhamento de RMS

<!--en:59724c9e-->
Para uma matriz oculta de pesos $m \times n$ dada por $\mathbf{W}$ com gradiente $\mathbf{G}_t$, o Muon atualiza o buffer de momento $\mathbf{M}_t$ ($\beta = 0.95$) e aplica cinco iterações de Newton–Schulz $\mathrm{NS}_5$ ao gradiente com avanço de Nesterov $\mathbf{G}_t + \beta\mathbf{M}_t$, combinadas com decaimento de pesos desacoplado :cite:`Liu.Su.Yao.ea.2025`:

<!--en:f833cb5b-->
Por que multiplicar por $0.2\sqrt{\max(m, n)}$? Uma matriz ortogonal $m \times n$ dada por $\mathbf{U}\mathbf{V}^\top$ possui $\min(m, n)$ valores singulares unitários, norma de Frobenius $\sqrt{\min(m, n)}$ e RMS elemento a elemento $\sqrt{\min(m, n)/(mn)} = 1/\sqrt{\max(m, n)}$. Multiplicar por $0.2\sqrt{\max(m, n)}$ confere à atualização um RMS elemento a elemento de $0.2\,\eta$ independentemente das dimensões da matriz — igualando o passo empírico RMS elemento a elemento de $\sim 0.2\,\eta$ do AdamW medido na :numref:`sec_adam`, de modo que ambos os otimizadores possam compartilhar a mesma taxa de aprendizado $\eta$ e o mesmo decaimento de pesos $\lambda$ :cite:`Liu.Su.Yao.ea.2025`.

<!--en:ce156b91-->
Escrevemos o Muon do zero para enxergar cada passo, mas o framework também inclui uma implementação nativa. Como suas configurações se relacionam ao fator $0.2\sqrt{\max(m, n)}$ da :eqref:`eq_muon-update`? Para descobrir, damos um único passo a partir de pesos nulos sobre um gradiente gaussiano $96 \times 64$, uma vez com nossa implementação e outra com a da biblioteca, e comparamos as duas atualizações:

<!--en:4e9314eb-->
As duas atualizações concordam dentro de cerca de um por cento, e ambas têm um RMS elemento a elemento de cerca de $0.18\,\eta$. Esse valor fica um pouco abaixo do nominal $0.2\,\eta$ porque cinco iterações de Newton–Schulz deixam os valores singulares distribuídos entre $0.68$ e $1.13$, e não exatamente em $1$. Os experimentos abaixo mantêm nossa própria implementação.

<!--en:2aed377b-->
`torch.optim.Muon` aceita apenas parâmetros 2D; por isso, vieses, parâmetros de normalização e embeddings ainda exigem um segundo otimizador. Sua opção `adjust_lr_fn='match_rms_adamw'` corresponde ao fator $0.2\sqrt{\max(m, n)}$; o padrão, `'original'`, multiplica por $\sqrt{\max(1, m/n)}$, e o decaimento de pesos padrão é $0.1$. A biblioteca executa Newton–Schulz em bfloat16, o que explica a diferença de cerca de um por cento entre as duas atualizações.

<!--en:b096c4d0-->
`optax.contrib.muon` recebe a constante do fator como `consistent_rms`: o valor $0.2$ fornece $0.2\sqrt{\max(m, n)}$ e, sem ele, a atualização é multiplicada por $\sqrt{\max(1, \text{fan-out}/\text{fan-in})}$. Ele aplica o Muon aos parâmetros 2D e o Adam aos demais, de modo que o modelo inteiro pode ser entregue diretamente a ele.

<!--en:4daae54f-->
### Grupos de Parâmetros e Otimizador Híbrido

<!--en:97795973-->
Em `TinyLM`, direcionar as $8$ matrizes internas dos blocos (`qkv`, `proj`, `mlp1`, `mlp2` nos $2$ blocos) para o Muon e os $22$ tensores restantes (embeddings, vetores de LayerNorm, vieses e cabeça de saída) para o AdamW atribui $393{,}216$ dos $470{,}784$ parâmetros ($84\%$) ao Muon. Como o Muon armazena apenas um buffer de momento por parâmetro em vez dos dois momentos do AdamW, o otimizador híbrido reduz em $42\%$ a memória total de estado do otimizador.

<!--en:058ac43a-->
Combinamos então `Muon` (com decaimento de pesos desacoplado sobre as matrizes ocultas 2D) e `AdamW` (sem decaimento de pesos nos demais parâmetros) em um único otimizador híbrido via `muon_adamw`:

<!--en:c87b66e2-->
### Comparação com o AdamW

<!--en:192729aa-->
Avaliamos o híbrido Muon+AdamW contra o AdamW padrão ao longo de $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}, 10^{-1}\}$ com $\lambda = 0.1$ nas matrizes ocultas por $2{,}000$ passos a partir de pesos iniciais compartilhados, medindo a perda de validação a cada $250$ passos. Executamos primeiro a varredura do baseline `adamw` via `run_lm`:

<!--en:fda4616d-->
Em seguida, varremos o híbrido `muon_adamw` exatamente sobre a mesma grade de taxas de aprendizado `lrs` e a mesma semente inicial `seed`:

<!--en:bd9a3371-->
Comparando cada otimizador em sua melhor taxa de aprendizado de validação (`best_adamw` e `best_muon`), traçamos as curvas suavizadas de treinamento e de validação e tabulamos o passo no qual a perda de validação cai abaixo de $1.6$ nats ao lado da janela utilizável de taxas de aprendizado:

<!--en:08ca519c-->
Em `TinyLM`, o Muon+AdamW abre uma vantagem de validação $>0.1$ nat no passo $500$, cruza o limiar de $1.6$ nat pelo menos um ponto de verificação ($250$ passos) antes do AdamW e amplia a janela utilizável de taxas de aprendizado até $\eta = 3 \times 10^{-2}$ (em que o AdamW termina bem acima de $2$ nats porque gradientes iniciais de posto $1$ sob normalização elemento a elemento podem ter norma espectral $\sqrt{\min(m, n)}$ vezes maior do que uma atualização ortogonalizada).

<!--en:425d6803-->
Em escalas maiores, a vantagem é menor e menos documentada. Com decaimento completo da taxa de aprendizado, :citet:`Wen.Hall.Ma.ea.2025` medem reduções de passos sobre um AdamW cuidadosamente ajustado que diminuem conforme o modelo cresce, de cerca de $1.4\times$ em $0.1\text{B}$ de parâmetros para cerca de $1.1\times$ em $1.2\text{B}$. :citet:`Liu.Su.Yao.ea.2025` relatam aproximadamente o dobro da eficiência computacional do AdamW em seus próprios experimentos de escalonamento. O Kimi K2, com um trilhão de parâmetros, foi treinado com o Muon e corte dos logits de atenção :cite:`Kimi.Team.2025`, mas não existe uma execução equivalente com o AdamW nessa escala para comparação. A economia no estado do otimizador, de quase metade, independe da escala.

<!--en:30ac03ff-->
## Resumo

<!--en:79bec545-->
A descida mais íngreme é definida em relação à bola normada que limita a atualização: a bola euclidiana $\ell_2$ produz o SGD, a caixa de coordenadas $\ell_\infty$ produz a descida pelo sinal (suavizada pelo Adam), e a bola da norma espectral $\|\Delta\mathbf{W}\|_2 \le \eta$ produz o gradiente ortogonalizado $-\eta\mathbf{U}\mathbf{V}^\top$, que avança igualmente ao longo de cada direção singular ativa de um operador matricial. O **Muon** aproxima $\mathbf{U}\mathbf{V}^\top$ sobre o buffer de momento de Nesterov de cada matriz oculta 2D de pesos por meio de cinco iterações de um polinômio quíntico ajustado de Newton–Schulz na :eqref:`eq_muon-quintic`, escalona a atualização por $0.2\sqrt{\max(m, n)}$ para igualar o passo RMS por elemento do AdamW e aplica decaimento de pesos desacoplado, deixando embeddings, vetores 1D e a cabeça de leitura a cargo do AdamW. Em `TinyLM`, esse híbrido Muon+AdamW acelera a convergência inicial, permanece estável em taxas de aprendizado $3\times$ maiores do que o AdamW e reduz em $42\%$ a memória de estado do otimizador.

<!--en:2294243a-->
## Exercícios

<!--en:9a685631-->
1. **Cota sobre elementos diagonais e unicidade do passo espectral.** Sejam $\mathbf{U} \in \mathbb{R}^{m \times r}$ e $\mathbf{V} \in \mathbb{R}^{n \times r}$ matrizes de colunas ortonormais. Mostre que $\|\mathbf{U}^\top\mathbf{A}\mathbf{V}\|_2 \le \|\mathbf{A}\|_2$ e $|(\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii}| \le \|\mathbf{A}\|_2$, e determine quando o minimizador $\Delta\mathbf{W}^\star = -\eta\mathbf{U}\mathbf{V}^\top$ na :eqref:`eq_muon-spectral-step` é único.
   :exlabel:`ex_muon-diagonal-entry`

<!--en:c75f5092-->
1. [code] **RMS empírico da atualização e espectro de valores singulares.** Instrumente `Muon` em `TinyLM` para acompanhar o RMS por elemento de $\Delta\mathbf{W} / \eta$ ao longo de $2{,}000$ passos e compare o espectro de valores singulares de um gradiente de minilote único $\mathbf{G}_t$ contra o buffer de momento $\mathbf{M}_t$ no passo $0$ e no passo $500$.
   :exlabel:`ex_muon-step-size`

<!--en:6560717a-->
1. [code] **Número de iterações de Newton–Schulz e grau do polinômio.** Compare `num_iters` $\in \{1, 3, 5, 10\}$ com a quíntica ajustada da :eqref:`eq_muon-quintic` contra $5$ iterações da cúbica clássica $p(x) = 1.5x - 0.5x^3$ em `TinyLM`, informando a perda de validação e o tempo real por passo.
   :exlabel:`ex_muon-iterations`

<!--en:b648b5d9-->
1. [code] **Por que os embeddings permanecem com o AdamW.**
   :exlabel:`ex_muon-embeddings`
    1. Se uma matriz de gradiente $m \times n$ dada por $\mathbf{M}$ possui apenas $r \le n$ linhas não nulas linearmente independentes (correspondentes a $r$ tokens distintos em um minilote), mostre que toda linha ativa de $\mathbf{U}\mathbf{V}^\top$ tem norma $\ell_2$ unitária independentemente de o respectivo token ter ocorrido uma vez ou $500$ vezes.
    1. Mova `token_emb` para o grupo de parâmetros do Muon em `TinyLM` e verifique empiricamente que a perplexidade de validação degrada-se em comparação a manter `token_emb` no grupo do AdamW.

<!--en:cd9d3531-->
[Discussões](https://d2l.discourse.group/t/36764)

<!--en:c6c95b7f-->
Pré-condicionamento Matricial e Muon<br>**descida mais íngreme sob bolas normadas · norma espectral e UVᵀ · quíntica de Newton–Schulz · alinhamento de RMS · híbrido Muon+AdamW**

<!--en:d7fc58d1-->
::: {.slide title="Matrizes de Pesos São Operadores Lineares, Não Vetores Planos"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:b53781d0-->
- **Cegueira a permutações dos métodos elemento a elemento:** SGD, momento e AdamW tratam $\mathbf{W} \in \mathbb{R}^{m \times n}$ como $mn$ coordenadas independentes — embaralhar os elementos de $\mathbf{W}$ deixa inalterados os passos do AdamW.

<!--en:f52b4369-->
- **Geometria de operadores ($83.5\%$ de `TinyLM`):** matrizes internas 2D de pesos mapeiam ativações de camada $\mathbf{x} \in \mathbb{R}^n \mapsto \mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$.

<!--en:29776c00-->
- **Questão central:** qual é a direção de descida mais íngreme quando limitamos o deslocamento das ativações $\Delta\mathbf{y} = \Delta\mathbf{W}\,\mathbf{x}$?

<!--en:861bf260-->
::: {.slide title="A Descida Mais Íngreme Depende da Bola Normada"}

<!--en:847a5857-->
[Geometria da Descida Mais Íngreme]{.kicker}

<!--en:06b9879f-->
Dada a expansão de Taylor de primeira ordem $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle\mathbf{g}, \mathbf{d}\rangle$, o passo de descida mais íngreme de raio $\eta > 0$ sob uma norma $\|\cdot\|$ resolve (Bernstein e Newhouse, 2024):

<!--en:d499e476-->
- **1. Bola euclidiana ($\|\mathbf{d}\|_2 \le \eta$):** minimizado ao longo do gradiente negativo $\mathbf{d}^\star = -\eta\,\frac{\mathbf{g}}{\|\mathbf{g}\|_2}$ (a direção do **SGD**).

<!--en:0f68f2a3-->
- **2. Caixa de coordenadas ($\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$):** empurra cada coordenada até seu vértice $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$ (**descida pelo sinal**, suavizada pelo **Adam**).

<!--en:8fd1ec29-->
::: {.slide title="Medindo Passos Matriciais pela Norma Espectral de Operador"}

<!--en:1197854b-->
[Geometria de Operadores Matriciais]{.kicker}

<!--en:c145343f-->
- **A norma espectral limita o deslocamento das ativações:**
  $$\|\Delta\mathbf{W}\,\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2\,\|\mathbf{x}\|_2, \quad \|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$$

<!--en:e77f880f-->
- **SVD vs. norma de Frobenius:** para $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$, $\|\mathbf{G}\|_2 = \sigma_1$ mede o maior estiramento direcional, ao passo que $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ superestima uma atualização ortogonal com $r=128$ em $\sqrt{128} \approx 11.3\times$.

<!--en:51faf65e-->
::: {.slide title="Sob a Norma Espectral, a Descida Mais Íngreme É UVᵀ"}

<!--en:f1b01b59-->
[O Gradiente Ortogonalizado]{.kicker}

<!--en:44525c27-->
- **A descida espectral mais íngreme substitui todo valor singular ativo por $1$:**
  $$\Delta\mathbf{W}^\star = \operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\; \langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$$

<!--en:669a550c-->
- **Demonstração por dualidade do traço:** para $\|\mathbf{A}\|_2 \le 1$, temos $\langle\mathbf{G}, \mathbf{A}\rangle = \sum_{i=1}^r \sigma_i (\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii} \ge -\sum_{i=1}^r \sigma_i = -\|\mathbf{G}\|_*$, atingido em $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$.

<!--en:88cb1f6d-->
::: {.slide title="Por Que a Descida pelo Sinal Elemento a Elemento Pode Colapsar para Posto 1"}

<!--en:3135b2f3-->
[Equalização Elemento a Elemento vs. Espectral]{.kicker}

<!--en:3c1b954f-->
- Considere $\mathbf{G} = \begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix}$ ($\sigma_1 \approx 3.41, \sigma_2 \approx 0.59$):
  - **Euclidiana ($-\mathbf{G}/\|\mathbf{G}\|_F$):** valores singulares $(0.99, 0.17)$ subalimentam a segunda direção.
  - **Caixa de coordenadas ($-\operatorname{sign}(\mathbf{G}) = -\mathbf{1}\mathbf{1}^\top$):** valores singulares $(2.00, 0.00)$ **colapsam para posto 1**.
  - **Espectral ($-\mathbf{U}\mathbf{V}^\top = -\mathbf{I}_2$):** valores singulares **$(1.00, 1.00)$** dão um passo completo ao longo de cada modo ortogonal de características.

<!--en:a79a30f8-->
::: {.slide title="Três Geometrias de Norma e Conexão com o Shampoo"}

<!--en:18db82cd-->
[Unificando Pré-condicionadores]{.kicker}

<!--en:22e5bdca-->
| Restrição de norma | Direção mais íngreme | Redução linearizada | Grupo adequado de parâmetros |

<!--en:4e1b7052-->
| **Euclidiana ($\|\mathbf{d}\|_2 \le \eta$)** | $-\eta\,\mathbf{g}/\|\mathbf{g}\|_2$ | $\eta\,\|\mathbf{g}\|_2$ | Vetor não estruturado (SGD) |

<!--en:ce778d11-->
| **Caixa de coordenadas ($\|\mathbf{d}\|_\infty \le \eta$)** | $-\eta\,\operatorname{sign}(\mathbf{g})$ | $\eta\,\|\mathbf{g}\|_1$ | Embeddings, normas/vieses 1D, cabeça de leitura (AdamW) |

<!--en:5f8f20a8-->
| **Espectral ($\|\Delta\mathbf{W}\|_2 \le \eta$)** | $-\eta\,\mathbf{U}\mathbf{V}^\top$ | $\eta\,\|\mathbf{G}\|_* = \eta\sum_i \sigma_i$ | Matrizes densas 2D ocultas de projeção (Muon) |

<!--en:dab4bb0b-->
- **O Muon é o Shampoo sem memória:** o **Shampoo** (Gupta et al., 2018) acumula matrizes de Gram esquerda e direita $\mathbf{L}_t = \sum_{s \le t}\mathbf{G}_s\mathbf{G}_s^\top$ e $\mathbf{R}_t = \sum_{s \le t}\mathbf{G}_s^\top\mathbf{G}_s$ para pré-condicionar via $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$. Avaliado em uma única matriz $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$:
  $$(\mathbf{G}\mathbf{G}^\top)^{-1/4}\,\mathbf{G}\,(\mathbf{G}^\top\mathbf{G})^{-1/4} = \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\mathbf{U}^\top \cdot \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \cdot \mathbf{V}\boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top = \mathbf{U}\mathbf{V}^\top$$

<!--en:0dd6c57f-->
::: {.slide title="Ortogonalização sem SVD: Polinômios Matriciais Ímpares"}

<!--en:90ef9d24-->
[Iteração de Newton–Schulz]{.kicker}

<!--en:d65255f4-->
- **Polinômios matriciais ímpares preservam os vetores singulares:** para $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ e $\mathbf{A} = \mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$:
  $$p(\mathbf{X}) = (a\mathbf{I} + b\mathbf{A} + c\mathbf{A}^2)\mathbf{X} = \mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$$

<!--en:3cc3ded6-->
- **Receita em duas etapas na GPU:**
  1. Normalize $\mathbf{X}_0 = \mathbf{G} / (\|\mathbf{G}\|_F + \epsilon)$ para que $\sigma_i \in [0, 1]$.
  2. Aplique $\mathbf{X}_{k+1} = p(\mathbf{X}_k)$ por $5$ passos rápidos de multiplicação matricial para que $p^{(5)}(\sigma_i) \approx 1$.

<!--en:4e979f50-->
::: {.slide title="O Polinômio Quíntico Ajustado de Newton–Schulz de Jordan et al."}

<!--en:e4128d7a-->
[Trocando Exatidão Assintótica por Velocidade em 5 Passos]{.kicker}

<!--en:0a704b16-->
- A cúbica clássica $p(x) = 1.5x - 0.5x^3$ converge assintoticamente para $1$, mas sua pequena inclinação na origem ($p'(0) = 1.5$, logo $1.5^5 \approx 7.6$) eleva valores singulares pequenos devagar demais ao longo de $5$ iterações.

<!--en:1aa93dc7-->
- **A quíntica ajustada do Muon** (Jordan et al., 2024) maximiza a inclinação inicial $p'(0) = 3.4445$ ($3.4445^5 \approx 485\times$ de amplificação):
  $$p(x) = 3.4445\,x - 4.7750\,x^3 + 2.0315\,x^5$$

<!--en:8b9c617b-->
- Após $5$ iterações, todo valor singular em $[0.0015, 1]$ cai dentro da faixa **$[0.68, 1.13]$**.

<!--en:5438a9aa-->
::: {.slide title="Implementando Newton–Schulz e Seu Custo em FLOPs"}

<!--en:ea34d214-->
[Ortogonalização Rápida em GPU]{.kicker}

<!--en:bf01a058-->
- **Transpondo matrizes altas ($m > n$):** quando $m > n$, transpomos $\mathbf{X} \leftarrow \mathbf{M}^\top$ para que a matriz de Gram $\mathbf{A} = \mathbf{X}\mathbf{X}^\top$ tenha a menor dimensão $\min(m,n) \times \min(m,n)$.

<!--en:1b2e0861-->
- **Sobrecusto desprezível de FLOPs em escala:**
  - Para uma matriz $m \times n$ ($m \le n$) e tamanho de lote em tokens $B$, $5$ passos de Newton–Schulz custam $5(4m^2 n + 2m^3)$ FLOPs vs. $6mnB$ FLOPs das passagens direta + reversa.
  - O sobrecusto é $\sim \frac{5m}{B}$: **$<1\%$** em tamanhos de lote de produção ($B \sim 5 \times 10^5$ tokens) e $\sim 12\%$ em `TinyLM` ($m = 128, B = 4{,}096$).

<!--en:40019407-->
::: {.slide title="Colapso do Espectro de Valores Singulares sob Newton–Schulz"}

<!--en:3aff906a-->
[Achatamento do Espectro]{.kicker}

<!--en:8abffa1c-->
- Aplicar `newton_schulz` a uma matriz gaussiana $96 \times 64$ dada por $\mathbf{G}$ (cujos valores singulares normalizados cobrem $[0.02, 0.22]$) evidencia rápido colapso do espectro:
  - **$k = 1$:** elevados em até $3.44\times$.
  - **$k = 3$:** todo o espectro comprimido em $[0.68, 1.20]$.
  - **$k = 5$:** achatado em $[0.68, 1.13]$.

<!--en:549e8cc9-->
- **Amortecimento natural de ruído:** qualquer valor singular residual abaixo de $0.15\%$ de $\|\mathbf{G}\|_F$ ($0.68 / 3.4445^5 \approx 0.0014$) permanece pequeno em vez de ser amplificado até $1$.

<!--en:5b4296f8-->
::: {.slide title="A Atualização Completa do Muon e o Alinhamento de RMS"}

<!--en:e14d8b60-->
[Igualando a Taxa de Aprendizado do AdamW]{.kicker}

<!--en:e129c287-->
- **Atualização do Muon ($\beta = 0.95$, Liu et al., 2025):**
  $$\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\;\mathrm{NS}_5(\mathbf{G}_t + \beta\mathbf{M}_t)$$

<!--en:408df713-->
- **Por que tirar a média antes de $\mathrm{NS}_5$?** Extrai direções singulares persistentes ao longo de $20$ passos antes de aplicar a ortogonalização não linear.

<!--en:8b31d973-->
- **Por que $0.2\sqrt{\max(m, n)}$?** Como $\text{RMS}(\mathbf{U}\mathbf{V}^\top) = 1/\sqrt{\max(m,n)}$, esse multiplicador define o passo RMS elemento a elemento em **$0.2\,\eta$**, igualando o AdamW para que ambos compartilhem uma única $\eta$ e um único $\lambda$.

<!--en:757b8914-->
::: {.slide title="Implementando o Muon do Zero"}

<!--en:a4fbb6b9-->
[Implementação em Código]{.kicker}

<!--en:57287f91-->
`Muon` mantém **um buffer de momento (`buf`) por parâmetro**, metade do estado de otimizador do AdamW:

<!--en:184a948b-->
::: {.slide title="Particionando Parâmetros: o Híbrido Muon + AdamW"}

<!--en:493c4f4c-->
[Arquitetura Híbrida]{.kicker}

<!--en:8fcdee72-->
- A geometria de norma espectral aplica-se especificamente a transformações lineares densas entre vetores contínuos de ativação:
  - **Direcionados ao Muon ($8$ tensores, $393{,}216$ parâmetros, $83.5\%$):** todas as matrizes internas 2D dos blocos (`qkv`, `proj`, `mlp1`, `mlp2` em ambos os blocos Transformer), com decaimento de pesos desacoplado $\lambda = 0.1$.
  - **Direcionados ao AdamW ($22$ tensores, $77{,}568$ parâmetros, $16.5\%$):** tabelas de consulta de embeddings de tokens/posições, vieses 1D e escalas de LayerNorm, além da cabeça de leitura `head` do vocabulário ($\lambda = 0$).

<!--en:2183e6e8-->
- **Redução de 42% na memória de estado do otimizador:** armazenar 1 buffer em $83.5\%$ dos parâmetros e 2 buffers em $16.5\%$ consome $0.835(1) + 0.165(2) = 1.165$ buffers/parâmetro em vez de $2.0$ ($58\%$ da memória de estado do AdamW).

<!--en:b3f612d1-->
::: {.slide title="Avaliando Muon + AdamW vs. AdamW em TinyLM"}

<!--en:6a8b4076-->
[Trajetórias de Treinamento e Validação]{.kicker}

<!--en:6b52c6b0-->
- Varrendo tanto `AdamW` quanto o híbrido `Muon + AdamW` sobre $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}, 10^{-1}\}$ ($\lambda = 0.1$ nas matrizes ocultas, $2{,}000$ passos a partir de pesos iniciais idênticos):
  - **Rápido avanço inicial:** no passo $500$, o Muon+AdamW lidera na perda de validação por **$>0.10$ nats** (cerca de $1.7$–$1.75$ vs. $1.88$ nats).
  - **Cruzamento antecipado de limiar:** cruza $1.60$ nats de validação pelo menos **$250$ passos antes** do AdamW.

<!--en:dc723930-->
::: {.slide title="Estabilidade em Taxas Altas: Muon+AdamW Treina com Taxa 3× Maior"}

<!--en:ad21732d-->
[Janela Utilizável de Taxas de Aprendizado]{.kicker}

<!--en:9d986920-->
- **Varredura de taxas de aprendizado do AdamW:**
  - Em $\eta = 0.03$ ($3\times$ acima do topo de sua janela utilizável, $\eta = 0.01$), o AdamW estagna acima de $2.4$ nats porque atualizações iniciais de sinal de posto 1 possuem norma espectral $\sqrt{\min(m,n)} \approx 11\times$ maior do que uma atualização ortogonalizada de mesmo RMS por elemento.

<!--en:921a2dde-->
- **Varredura do híbrido Muon + AdamW:**
  - Ao limitar a norma espectral de toda atualização nas matrizes ocultas, o híbrido permanece treinável em $\eta = 0.03$ (perda de validação de cerca de $1.67$), ampliando em $3\times$ para cima a janela utilizável de taxas de aprendizado.

<!--en:8b35c6c5-->
::: {.slide title="Escalonando o Muon para Pré-treinamentos Longos e QK-Clip"}

<!--en:e52359b6-->
[Cuidados no Pré-treinamento de Longo Horizonte]{.kicker}

<!--en:5cd76a59-->
- **As reduções de passos diminuem com a escala: ≈1.4× em 0.1B para ≈1.1× em 1.2B de parâmetros (Wen et al., 2025).** O Kimi K2 (1T, 2025) treina com o Muon, sem execução em AdamW para comparar. Execuções longas exigem duas salvaguardas:

<!--en:43e4deb9-->
- **1. Decaimento de pesos desacoplado ($\lambda > 0$) é obrigatório:** como $\mathrm{NS}_5$ normaliza os valores singulares para $\sim 1$ a cada passo, as normas dos pesos $\|\mathbf{W}\|_F$ crescem ilimitadamente sem a contração $(1-\eta\lambda)$.

<!--en:8e631e30-->
- **2. QK-Clip bilinear:** os logits de atenção $\mathbf{q}^\top\mathbf{k} = \mathbf{x}^\top\mathbf{W}_Q^\top\mathbf{W}_K\mathbf{x}$ são produto de duas matrizes; reescalonar $\mathbf{W}_Q, \mathbf{W}_K$ quando os maiores logits excedem $100$ evita a saturação do softmax.

<!--en:3ef29bd6-->
::: {.slide title="Teste de Conceitos: Norma Espectral, Quíntica e Escala RMS"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:8e74b271-->
Calcule a resposta numérica exata para cada questão de projeto do Muon:

<!--en:3b5d9f15-->
1. **Alinhamento do RMS por elemento:** para a primeira matriz de MLP de `TinyLM`, $\mathbf{W} \in \mathbb{R}^{512 \times 128}$, qual é a norma de Frobenius e o RMS por elemento de uma matriz ortogonal exata $\mathbf{U}\mathbf{V}^\top \in \mathbb{R}^{512 \times 128}$, e em que valor o multiplicador $0.2\sqrt{\max(512, 128)}$ transforma esse RMS por elemento?

<!--en:aab193ca-->
2. **Por que os embeddings permanecem com o AdamW:** suponha que um minilote contenha o token $A$ $500$ vezes e o token $B$ uma vez, de modo que a matriz de gradiente de embeddings $\mathbf{G}$ possua duas linhas não nulas $\mathbf{g}_A \perp \mathbf{g}_B$ com $\|\mathbf{g}_A\|_2 = 500\,\|\mathbf{g}_B\|_2$. O que a ortogonalização exata $\mathbf{U}\mathbf{V}^\top$ faz a essas duas linhas, e o que o AdamW faz em vez disso?

<!--en:80584480-->
3. **Alcance de Newton–Schulz em 3 vs. 5 passos:** dada a inclinação inicial da quíntica $p'(0) = 3.4445$, quão grande precisa ser um valor singular normalizado $\sigma / \|\mathbf{G}\|_F$ para atingir $0.68$ em $3$ iterações versus em $5$ iterações?

<!--en:de3e4419-->
::: {.slide title="Teste de Conceitos: Norma Espectral, Quíntica e Escala RMS (Respostas)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:d475a1b7-->
1. $\mathbf{U}\mathbf{V}^\top$ possui $\min(512, 128) = 128$ valores singulares unitários; logo, $\|\mathbf{U}\mathbf{V}^\top\|_F = \sqrt{128}$ distribuída em $512 \times 128 = 65{,}536$ elementos, resultando em RMS por elemento $\sqrt{\frac{128}{512 \times 128}} = \frac{1}{\sqrt{512}} \approx 0.0442$. Multiplicar por $0.2\sqrt{512} \approx 4.525$ produz um RMS por elemento exato de **$0.2$**.

<!--en:c5cbd933-->
2. Ambas as linhas ativas de $\mathbf{U}\mathbf{V}^\top$ passam a ter norma $\ell_2$ unitária (acoplando direções de tokens raros e frequentes no vocabulário), ao passo que o AdamW normaliza independentemente cada elemento de linha por sua própria EMA histórica $\sqrt{\hat{v}_{t,ij}}$.

<!--en:b66c8e38-->
3. Três passos amplificam valores pequenos em no máximo $3.4445^3 \approx 40.9$, exigindo $\sigma/\|\mathbf{G}\|_F \ge 0.68/40.9 \approx$ **$1.66\%$**; cinco passos amplificam em $3.4445^5 \approx 485$, alcançando até **$0.14\%$**.

<!--en:cdd0014a-->
::: {.slide title="Resumo: Bolas Normadas, Newton–Schulz e Muon"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:6e132752-->
| Conceito / componente | Fórmula matemática | Propriedade computacional / de memória | Papel no aprendizado profundo |

<!--en:cfebe371-->
| **Descida espectral mais íngreme** | $\operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$ | Iguala a $1$ todos os valores singulares ativos de $\mathbf{G}$; queda $\eta\|\mathbf{G}\|_*$ | Limita o pior deslocamento de ativação $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2 \le \eta$ |

<!--en:d6207780-->
| **Quíntica de Newton–Schulz** | $p(\mathbf{X}) = 3.4445\mathbf{X} - 4.7750\mathbf{A}\mathbf{X} + 2.0315\mathbf{A}^2\mathbf{X}$ | $5$ multiplicações matriciais elevam $\sigma/\|\mathbf{G}\|_F \ge 0.15\%$ para $[0.68, 1.13]$ | Aproxima $\mathbf{U}\mathbf{V}^\top$ em GPUs com sobrecusto $\sim 5m/B < 1\%$ em FLOPs |

<!--en:6394cbe8-->
| **Atualização e escala do Muon** | $\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\,\mathrm{NS}_5(\mathbf{G}_t+\beta\mathbf{M}_t)$ | $1$ buffer de momento por matriz ($\beta = 0.95$); RMS por elemento $\approx 0.2\eta$ | Compartilha $\eta$ e $\lambda$ diretamente com o AdamW; corta estado em $42\%$ |

<!--en:9496eb5e-->
| **Híbrido Muon + AdamW** | Muon nas matrizes ocultas 2D ($84\%$); AdamW em emb/head/1D ($16\%$) | Taxa máxima estável $3\times$ maior em `TinyLM`; $\approx 1.4\times$ menos passos em 0.1B, $\approx 1.1\times$ em 1.2B | Combine com decaimento desacoplado $\lambda > 0$ (e QK-Clip em escala extrema) |

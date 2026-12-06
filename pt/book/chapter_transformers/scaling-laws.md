<!--en:b7e6a72e-->
# Leis de Escala

<!--en:c4c0d6c2-->
Ao pré-treinar um modelo de linguagem Transformer (:numref:`sec_gpt`), duas grandezas macroscópicas determinam a conta de computação: o número de **parâmetros fora dos embeddings $N$** nos $L$ blocos Transformer e o número de **tokens de treinamento $D$** processados pelo otimizador. Como cada token exige um número previsível de operações em ponto flutuante (FLOPs) por parâmetro, um orçamento fixo de computação de treinamento $C$ (em FLOPs) impõe uma contrapartida direta entre o tamanho do modelo $N$ e o orçamento de dados $D$: devemos treinar um modelo maior por menos passos, ou um modelo menor sobre mais tokens?

<!--en:71ccda42-->
As **leis de escala neurais** empíricas :cite:`kaplan2020scaling` revelaram que a perda de entropia cruzada de validação segue uma superfície suave em lei de potência $\mathcal{L}(N, D)$ ao longo de ordens de grandeza em $N$ e $D$. :citet:`hoffmann2022training` mostraram então que minimizar a perda sob computação fixa de pré-treinamento $C \approx 6 N D$ requer escalar os parâmetros do modelo $N^*(C)$ e os tokens de treinamento $D^*(C)$ em **igual proporção** ($N^* \propto C^{1/2}, D^* \propto C^{1/2}$, com cerca de $D^* / N^* \approx 20$ tokens por parâmetro, :numref:`fig_mdl-transformers-chinchilla`). Esta seção deduz o censo de parâmetros $N \approx 12 L d^2$ e a regra de FLOPs $C \approx 6 N D$, verifica ambos contra contadores exatos de operadores, executa uma grade de escala de 15 modelos em 5 tamanhos e 3 orçamentos de tokens no WikiText-103 e explica por que contabilizar o **custo de inferência** desloca os modelos abertos modernos para o treinamento de modelos menores muito além da razão de Chinchilla.

<!--en:b9a7e99d-->
## Contando Parâmetros ($N \approx 12 L d^2$) e FLOPs ($C \approx 6 N D$)

<!--en:73aba09e-->
### Blocos vs. Embeddings

<!--en:3160c592-->
Em um `GPT` denso de $L$ blocos e largura oculta $d$ com atenção multicabeça padrão ($H_{\textrm{kv}} = H$) e largura `SwiGLU` $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ (:numref:`sec_transformer-block`):

<!--en:d6cebebe-->
- Cada subcamada de atenção contém quatro matrizes de projeção $d \times d$ ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$): **$4 d^2$** parâmetros.

<!--en:fdce0f52-->
- Cada FFN `SwiGLU` contém três matrizes ($\mathbf{W}_g, \mathbf{W}_1 \in \mathbb{R}^{d \times \frac{8}{3}d}$ e $\mathbf{W}_2 \in \mathbb{R}^{\frac{8}{3}d \times d}$): **$8 d^2$** parâmetros.

<!--en:6a6fc888-->
- Cada bloco contém, portanto, **$12 d^2$** parâmetros matriciais (mais $2d$ ganhos de `RMSNorm`), e $L$ blocos contêm

  $$N \;=\; 12 L d^2$$

  parâmetros matriciais fora dos embeddings, enquanto a tabela compartilhada de embeddings de tokens acrescenta $V d$ parâmetros:

<!--en:8a9d89b6-->
Verificamos que a contagem de parâmetros fora dos embeddings coincide com $12 L d^2$ (a menos dos termos desprezíveis $O(Ld)$ de ganhos de normalização e vieses) tanto em nosso `GPT` em nível de bytes de 6 blocos quanto no GPT-2 Small de 12 blocos:

<!--en:da12482e-->
### Seis FLOPs por Parâmetro e Token ($C \approx 6 N D$)

<!--en:ab1ec4af-->
Por que um token de treinamento consome aproximadamente $6 N$ FLOPs ao longo dos $N = 12 L d^2$ parâmetros de projeção linear?

<!--en:b42a6bac-->
1. **Passagem direta ($2 N$ FLOPs/token):** multiplicar um vetor de token $\mathbf{x} \in \mathbb{R}^{d_{\textrm{in}}}$ por uma matriz de pesos $\mathbf{W} \in \mathbb{R}^{d_{\textrm{in}} \times d_{\textrm{out}}}$ realiza $d_{\textrm{in}} d_{\textrm{out}}$ operações de multiplicação e soma $= 2 P$ FLOPs (em que $P = d_{\textrm{in}} d_{\textrm{out}}$ é o número de parâmetros da matriz). Somando sobre todos os $N$ parâmetros matriciais ao longo de $D$ tokens, obtemos $2 N D$ FLOPs na passagem direta.

<!--en:3811d602-->
2. **Passagem reversa ($4 N$ FLOPs/token):** retropropagar através de $\mathbf{Y} = \mathbf{X}\mathbf{W}$ exige *duas* multiplicações matriciais de tamanho $P$ por token: $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$ ($2P$ FLOPs) e $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ ($2P$ FLOPs), totalizando $4 N D$ FLOPs na passagem reversa.

<!--en:6753554b-->
Somar as passagens direta e reversa fornece a aproximação fundamental para a computação de treinamento :cite:`kaplan2020scaling`:

<!--en:c4d8ba6a-->
(Incluir os produtos escalares das pontuações de atenção $Q K^\top$ e $A V$ sobre uma janela de contexto de comprimento $T$ acrescenta $12 L T d D$ FLOPs, multiplicando $6 N D$ por $1 + \frac{T}{6d}$, fator próximo de $1$ sempre que $T \ll 6d$. Uma implementação que evita calcular a metade mascarada de uma matriz de atenção causal reduz essa correção pela metade.)

<!--en:e35a756b-->
### Conferindo a Aritmética contra Contadores de Hardware

<!--en:b0e9cd2e-->
Podemos verificar a :eqref:`eq_six_nd` diretamente contra contagens exatas de FLOPs do framework em um único passo de treinamento de `gpt(256, act='gelu')`:

<!--en:be97e161-->
`FlopCounterMode` do PyTorch contabiliza os FLOPs de cada operador.

<!--en:2f0d4996-->
A análise de custo do XLA contabiliza os FLOPs do programa compilado na CPU.

<!--en:3a148e0d-->
A passagem reversa medida custa cerca do dobro da passagem direta ($2.0\text{--}2.1\times$), e $6 N D$ (já contabilizados a cabeça compartilhada de saída e o termo de atenção $12 L T d D$) coincide com a contagem exata de operadores dentro de poucos pontos percentuais.

<!--en:84b18ab8-->
## Um Estudo de Escala em Miniatura no WikiText-103

<!--en:be99b4fa-->
### Cinco Tamanhos de Modelo em Três Orçamentos de Dados

<!--en:1a4381eb-->
Para observar na prática o comportamento de escala, treinamos uma grade de **15 modelos** no WikiText-103: cinco arquiteturas cobrindo $N \in [0.3\textrm{M}, 14\textrm{M}]$ parâmetros fora dos embeddings (`(d, L, H)` de `(96, 3, 4)` até `(384, 8, 8)`) cruzadas com três orçamentos de passos $s \in \{500, 1000, 2000\}$ passos (correspondentes a $D \in \{4.10\textrm{M}, 8.19\textrm{M}, 16.38\textrm{M}\}$ bytes de treinamento):

<!--en:6f3071c2-->
Com o corpus carregado, treinamos todas as $5 \times 3 = 15$ configurações `(size, budget)` usando taxas de aprendizado de pico escaladas pela largura $\eta = 2 \times 10^{-3} \cdot (256 / d)$ e registramos, para cada modelo, a contagem de parâmetros fora dos embeddings `Ns` e a entropia cruzada de validação `val`:

<!--en:99d9b157-->
### Perda em Função do Tamanho do Modelo, Orçamento de Dados e Computação

<!--en:544bdad0-->
Traçando a entropia cruzada de validação em função dos parâmetros fora dos embeddings $N$ em eixo logarítmico para cada orçamento de tokens $D$, bem como em função da computação total de treinamento $C = 6 N D$:

<!--en:32fec6eb-->
Traçar novamente as mesmas 15 perdas de validação contra a computação total de treinamento $C = 6 N D$ (e imprimir três execuções de computação semelhante, $C \approx 2\text{--}3 \times 10^{14}\textrm{ FLOPs}$ e diferindo por no máximo $2\times$) mostra como o tamanho ótimo do modelo desloca-se para cima à medida que cresce o orçamento de FLOPs:

<!--en:9c2394cd-->
Dois padrões destacam-se:

<!--en:800641f1-->
1. No maior orçamento de tokens ($2{,}000$ passos, $D = 16.4\textrm{M}$ bytes), a perda de validação diminui quase linearmente com $\log N$ nos modelos pequenos e médios antes de nivelar-se no maior modelo ($N = 14.16\textrm{M}$), ponto em que $2{,}000$ passos ($D/N \approx 1.2$ bytes por parâmetro) ainda deixam o modelo carente de dados frente a $14\textrm{M}$ de parâmetros.

<!--en:0d8dc7f6-->
2. Quando todas as 15 execuções são traçadas contra o total de FLOPs de treinamento $C = 6 N D$, sua envoltória inferior desenha a **fronteira de Pareto em computação**: com pouca computação, modelos pequenos vencem; com mais computação, modelos maiores os ultrapassam assim que recebem passos suficientes.

<!--en:0caaf108-->
## Alocação Ótima de Computação (Escala de Chinchilla)

<!--en:fa3d0698-->
### A Lei Paramétrica de Chinchilla

<!--en:dcf8a1fa-->
:citet:`hoffmann2022training` (e o reajuste de :citet:`Besiroglu.Erdil.Barnett.ea.2024`) modelam a superfície da perda de validação $\mathcal{L}(N, D)$ como a soma de um piso irredutível de entropia do texto $L_\infty$ e duas penalidades em lei de potência em $N$ e $D$:

<!--en:0bd0635c-->
### A Divisão Ótima em Computação ($N^*(C)$ e $D^*(C)$)

<!--en:e67a1825-->
Minimizar a :eqref:`eq_chinchilla_law` em relação a $N$ e $D$ sujeita a $C = 6 N D$ (substituindo $D = C / (6N)$ e impondo $\partial \mathcal{L} / \partial N = 0$) produz escala em lei de potência tanto para o tamanho ótimo do modelo $N^*(C)$ quanto para o orçamento ótimo de tokens $D^*(C)$:

<!--en:b48111c1-->
em que

<!--en:3c95af28-->
![Curvas de nível de perda da lei de Chinchilla com as constantes reajustadas de Besiroglu et al. (2024), apresentadas abaixo, sobre parâmetros e tokens de treinamento. Tracejado: orçamentos de mesma computação $C = 6ND$; pontos: o modelo ótimo em computação de cada orçamento; laranja: o caminho ótimo em computação. O quadrado do Chinchilla fica exatamente sobre o ótimo de seu orçamento, cobrindo o respectivo ponto; o Llama 3 8B, com orçamento próximo ao do Chinchilla, situa-se longe do caminho, com um décimo do tamanho ótimo.](../img/mdl-transformers-chinchilla.svg)

<!--en:fa5e0893-->
Como $\alpha \approx \beta \approx 0.34\text{--}0.37$, os expoentes satisfazem $a \approx b \approx 0.5$: quando a computação de treinamento $C$ aumenta em $100\times$, tanto o tamanho do modelo $N^*$ quanto os tokens de treinamento $D^*$ aumentam em $\sim 10\times$, mantendo aproximadamente constante a razão ótima em computação $D^* / N^* \approx 20$ tokens por parâmetro.

<!--en:c3d85ec4-->
Essa não foi a primeira resposta para a pergunta. Dois anos antes, :citet:`kaplan2020scaling` haviam ajustado leis de potência do mesmo tipo e concluído que a maior parte de qualquer computação extra deveria ir para o tamanho do modelo: $N^* \propto C^{0.73}$, restando apenas $D^* \propto C^{0.27}$ para os dados (:numref:`fig_mdl-transformers-kaplan-chinchilla`). Os dois estudos divergem sobretudo por causa do cronograma da taxa de aprendizado. Kaplan et al. usaram um único cronograma para todas as execuções e leram as perdas de orçamentos menores de tokens em pontos de verificação intermediários, nos quais a taxa de aprendizado ainda não havia decaído. Isso faz o treinamento com menos tokens parecer pior do que realmente é, subestimando a utilidade dos dados. Seus modelos também eram pequenos, com no máximo $1.5\textrm{B}$ de parâmetros. Hoffmann et al. treinaram modelos de até $16\textrm{B}$ de parâmetros e ajustaram o horizonte do decaimento por cosseno à duração de cada execução. Nossa grade acima fez o mesmo, razão pela qual cada uma de suas 15 execuções possui seu próprio horizonte de cosseno (o Exercício :exref:`ex_scaling-laws-frozen-learning-rate` mede o que ocorre caso contrário).

<!--en:6bd3bd5e-->
![Tamanho ótimo de modelo em função da computação de treinamento sob os dois expoentes publicados, $0.73$ (Kaplan et al.) e $0.5$ (Hoffmann et al.). Ambas as retas passam pelo mesmo modelo em $10^{18}$ FLOPs, e apenas suas inclinações vêm dos artigos. Um orçamento $100\times$ maior pede um modelo $29\times$ maior pelo primeiro expoente e $10\times$ maior pelo segundo. O quadrado marca o Chinchilla.](../img/mdl-transformers-kaplan-chinchilla.svg)

<!--en:d1633d65-->
A função `optimum` abaixo avalia a :eqref:`eq_chinchilla_optimum` no orçamento de treinamento do Chinchilla, $C = 5.76 \times 10^{23}$ FLOPs, primeiro com as constantes publicadas por Hoffmann et al. e depois com o reajuste de Besiroglu et al.:

<!--en:5168d889-->
### Treinando Além do Ótimo de Chinchilla para a Inferência

<!--en:e7c562b1-->
Por que o Llama 3 8B (:numref:`fig_mdl-transformers-chinchilla`) treinou um modelo de 8B de parâmetros em $15\textrm{T}$ de tokens ($D / N \approx 1{,}875$ tokens por parâmetro, quase $100\times$ a razão de Chinchilla) em vez de treinar um modelo ótimo segundo Chinchilla de $70\textrm{B}$ em $1.4\textrm{T}$ de tokens com a mesma computação de pré-treinamento $C \approx 7 \times 10^{23}$ FLOPs?

<!--en:1fcebce4-->
Porque Chinchilla minimiza **apenas os FLOPs de pré-treinamento $6 N D$**, ignorando os $2 N D_{\textrm{inf}}$ FLOPs de inferência e a memória de cache KV gastos ao servir o modelo após a implantação :cite:`Sardana.Portes.Doubov.ea.2024`. Percorrer uma curva de nível de perda constante $\mathcal{L}(N, D) = \mathcal{L}_{\textrm{target}}$ mostra que um modelo de 8B sobretreinado em $15\textrm{T}$ de tokens alcança perda próxima à de um modelo de $30\textrm{B}\text{--}40\textrm{B}$ alocado segundo Chinchilla, enquanto torna cada token subsequente de inferência $4\text{--}5\times$ mais barato de servir:

<!--en:30ac03ff-->
## Resumo

<!--en:ac4cdbb6-->
Um Transformer denso de $L$ camadas e largura $d$ com SwiGLU ($d_{\textrm{ff}} \approx \frac{8}{3}d$) contém **$N \approx 12 L d^2$** parâmetros matriciais fora dos embeddings ($4 L d^2$ na atenção e $8 L d^2$ na FFN) e consome **$C \approx 6 N D$** FLOPs de treinamento ao longo de $D$ tokens ($2 N D$ na passagem direta e $4 N D$ na reversa, :eqref:`eq_six_nd`). Sob a **lei de escala de Chinchilla** $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ (:eqref:`eq_chinchilla_law`), minimizar a perda de validação sob computação fixa de pré-treinamento $C = 6 N D$ escala parâmetros e tokens com expoentes $a = \beta/(\alpha+\beta) \approx 0.5$ e $b = \alpha/(\alpha+\beta) \approx 0.5$ (:eqref:`eq_chinchilla_optimum`–:eqref:`eq_chinchilla_allocation`), resultando em cerca de $D^* / N^* \approx 20$ tokens por parâmetro. Contabilizar a **computação de inferência ao longo da vida útil** ($2 N D_{\textrm{inf}}$) e a latência de serviço desloca o ótimo de computação total ao longo da curva de nível de perda constante rumo a modelos menores $N$ sobretreinados em centenas ou milhares de tokens por parâmetro.

<!--en:2294243a-->
## Exercícios

<!--en:517384ad-->
1. **Correção de FLOPs das pontuações de atenção ($1 + T / (6d)$).** A :eqref:`eq_six_nd` omite os produtos de pontuação e valor da atenção $\mathbf{Q}\mathbf{K}^\top$ e $\mathbf{A}\mathbf{V}$, bem como a cabeça de saída $\mathbf{H}^{(L)}\mathbf{E}^\top$.
   1. Mostre que, em um modelo de $L$ blocos com largura $d$ e janela de comprimento $T$, os produtos escalares diretos da atenção executam $4 L T^2 d$ FLOPs por janela ($4 L T d$ FLOPs por token), e que os produtos escalares diretos + reversos da atenção executam $12 L T d$ FLOPs por token (ou $6 L T d$ quando a simetria causal é explorada pelo FlashAttention).
   2. Tome a razão entre $6 L T d$ e $6 N = 72 L d^2$ para mostrar que a atenção causal acrescenta uma fração relativa de FLOPs igual a $T / (12 d)$ (ou $T / (6 d)$ sem pular blocos mascarados causais). Em qual comprimento de contexto $T^*$ a atenção iguala os FLOPs das projeções lineares do Llama 3 8B ($d = 4096$)?

<!--en:f84661f4-->
2. **Parâmetros totais vs. fora dos embeddings na grade de escala.** Cada modelo de nossa varredura de 5 tamanhos no WikiText-103 utilizou um vocabulário de bytes ($V = 256$), no qual $V d$ representa no máximo cerca de $7\%$ de $12 L d^2$. Repita `census` para as mesmas cinco arquiteturas `(d, L, H)` caso elas usassem um vocabulário BPE de $V = 128{,}256$ tokens (Llama 3). Que fração do total de parâmetros a tabela de embeddings representaria no menor modelo (`d=96, L=3`) contra o maior (`d=384, L=8`), e por que :citet:`kaplan2020scaling` ajustam leis de potência contra $N_{\textrm{non-emb}} = 12 L d^2$ em vez de $N_{\textrm{total}}$?
   :exlabel:`ex_scaling-laws-embedding-count`

<!--en:8e91ef28-->
3. **Horizonte de decaimento por cosseno vs. horizonte fixo de passos.** Em nosso estudo de escala com 15 execuções, cada orçamento $s \in \{500, 1000, 2000\}$ utilizou seu próprio cronograma de cosseno, decaindo a taxa de aprendizado até zero no passo $s$ (ajustar o cronograma à duração da execução foi a correção crucial de :citet:`hoffmann2022training` a :citet:`kaplan2020scaling`). Reexecute os três orçamentos para o modelo médio `(192, 4, 6)` usando um único horizonte fixo de cosseno `num_steps=2000` dentro de `LMOptimizer` e apenas lendo a perda de validação nos passos 500, 1000 e 2000. Em quanto deixar de decair a taxa de aprendizado em $s = 500$ e $s = 1000$ superestima a perda das execuções curtas?
   :exlabel:`ex_scaling-laws-frozen-learning-rate`

<!--en:a47d04bb-->
4. **Ajustando a lei de Chinchilla à nossa grade de 15 pontos.** Usando `scipy.optimize.minimize` (ou busca em grade + mínimos quadrados não lineares), ajuste os parâmetros $(L_\infty, A, B, \alpha, \beta)$ da :eqref:`eq_chinchilla_law` aos 15 pontos `(N, D, val_loss)` medidos em nossa varredura no WikiText-103. Quais expoentes de escala $a = \beta/(\alpha+\beta)$ e $b = \alpha/(\alpha+\beta)$ a grade de 15 pontos em nível de bytes produz?
   :exlabel:`ex_scaling-laws-fit-grid`

<!--en:a20fe21b-->
5. **Otimização da computação na vida útil com demanda de inferência $D_{\textrm{inf}}$.** Um modelo de tamanho $N$ treinado em $D$ tokens e implantado para servir $D_{\textrm{inf}}$ tokens de inferência consome um total de FLOPs ao longo da vida útil igual a $C_{\textrm{tot}}(N, D) = 6 N D + 2 N D_{\textrm{inf}}$.
   1. Usando multiplicadores de Lagrange sobre $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta} = \mathcal{L}_{\textrm{target}}$, mostre que, no mínimo de computação na vida útil $(N^*, D^*)$, a razão marginal satisfaz

      $$\frac{\beta B (D^*)^{-\beta}}{\alpha A (N^*)^{-\alpha}} \;=\; \frac{6 N^* D^*}{6 N^* D^* + 2 N^* D_{\textrm{inf}}} \;=\; \frac{1}{1 + \frac{D_{\textrm{inf}}}{3 D^*}}.$$

   2. Verifique que, quando $D_{\textrm{inf}} = 0$, essa condição recupera o equilíbrio de Chinchilla $\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$, e resolva numericamente para $(N^*, D^*)$ em $\mathcal{L}_{\textrm{target}} = \mathcal{L}(70\textrm{B}, 1.4\textrm{T})$ quando $D_{\textrm{inf}} \in \{10\textrm{T}, 100\textrm{T}, 500\textrm{T}\}$ tokens.
   :exlabel:`ex_scaling-laws-training-for-inference`

<!--en:ad025382-->
6. **Checkpointing de ativações e a regra $8 N D$.** O *checkpointing* completo de ativações em nível de bloco salva apenas a entrada $\mathbf{X}^{(\ell-1)}$ de cada bloco durante a passagem direta ($2 N D$ FLOPs) e recalcula a passagem direta de cada bloco uma vez durante a retropropagação antes de calcular os produtos matriciais reversos ($4 N D$ FLOPs). Mostre que o *checkpointing* de ativações altera a fórmula de computação de pré-treinamento de $C \approx 6 N D$ para $C \approx 8 N D$, e determine como substituir $6$ por $8$ na :eqref:`eq_chinchilla_optimum` reescala $N^*(C)$ e $D^*(C)$ sob orçamento fixo de FLOPs $C$.

<!--en:128c43b6-->
[Discussões](https://d2l.discourse.group/t/36780)

<!--en:e771fb7a-->
Leis de Escala Neurais e Treinamento Ótimo em Computação (Chinchilla)<br>**N ≈ 12Ld² e C ≈ 6ND · grade de escala com 15 modelos · curvas IsoFLOP · ótimo de Chinchilla · sobretreinamento para inferência**

<!--en:01b31777-->
::: {.slide title="Por Que uma Execução de 10²⁵ FLOPs Deve Ser Planejada Antes de Começar"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:57bce442-->
- Pré-treinar um modelo de linguagem de fronteira é um investimento único e não repetível que mobiliza milhares de GPUs por meses ($3.8 \times 10^{25}\text{ FLOPs}$ para o Llama 3 de 405B).

<!--en:c7f196dd-->
- **A questão fundamental de alocação:** dado um orçamento fixo de computação de treinamento $C \approx 6 N D$, como dividir $C$ entre os parâmetros do modelo $N$ e os tokens de treinamento $D$ para minimizar a perda de validação $\mathcal{L}(N, D)$?

<!--en:6e893d87-->
::: {.slide title="Censo de Parâmetros: Blocos (12Ld²) vs. Embeddings (Vd)"}

<!--en:90b25bbf-->
[Contabilidade de Parâmetros]{.kicker}

<!--en:4fe3c052-->
Em um Transformer denso de $L$ blocos e largura $d$ com $H_{\text{kv}} = H$ e `SwiGLU` ($d_{\text{ff}} \approx \frac{8}{3}d$), cada bloco guarda $4d^2$ pesos de atenção e $8d^2$ pesos na FFN:

<!--en:c85e2d1a-->
- **Vocabulário pequeno ($V = 256$ bytes):** a tabela de embeddings representa apenas $1.4\%$ do nosso modelo de $4.79\text{M}$ de parâmetros ($N_{\text{blocks}} = 12.01\,L d^2$).

<!--en:d5514c9c-->
- **Vocabulário BPE grande ($V = 50{,}257$ no GPT-2 Small):** as tabelas de embeddings e de posições somam $39.4\text{M}$ ($31.6\%$) dos $124.4\text{M}$ de parâmetros, enquanto os 12 blocos somam $85.0\text{M}$ ($12.02\,L d^2$).

<!--en:fd08bfb3-->
::: {.slide title="Implementando o Censo de Parâmetros"}

<!--en:90b25bbf-2-->
[Contabilidade de Parâmetros]{.kicker}

<!--en:445b2c32-->
::: {.slide title="Por Que o Treinamento Custa Seis FLOPs por Parâmetro e Token"}

<!--en:65fdc80c-->
[A Lei C ≈ 6ND]{.kicker}

<!--en:4998f802-->
- Para cada projeção linear $\mathbf{Y} = \mathbf{X}\mathbf{W}$ com $P = d_{\text{in}} d_{\text{out}}$ parâmetros ao longo de $D$ tokens:
  $$C \approx \underbrace{2 N D}_{\text{forward}} + \underbrace{4 N D}_{\text{backward}} = 6 N D$$

<!--en:3f5f8bbe-->
- **Passagem direta ($2P$ FLOPs/token):** $\mathbf{Y} = \mathbf{X}\mathbf{W}$.

<!--en:d3bf5a09-->
- **Passagem reversa ($4P$ FLOPs/token):** gradiente da ativação $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$ ($2P$) + gradiente dos pesos $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ ($2P$).

<!--en:80ec9019-->
::: {.slide title="Contabilizando os Produtos Escalares das Pontuações de Atenção"}

<!--en:547e34fe-->
[O Termo de FLOPs da Atenção]{.kicker}

<!--en:b0e8eced-->
- Dentro de cada bloco, a atenção calcula também $\mathbf{Q}\mathbf{K}^\top$ e $\mathbf{A}\mathbf{V}$ ($4Td$ FLOPs diretos/token contra $24d^2$ FLOPs de projeções lineares/token), gerando uma correção relativa de $T / (6d)$ (ou $T / (12d)$ pulando blocos mascarados causais).

<!--en:8416a8ec-->
- **Contexto curto ($T \ll 6d$):** apenas $\approx +8\%$ em nosso GPT em nível de bytes ($T = 128, d = 256$).

<!--en:5e7f7910-->
- **Cruzamento em contexto longo ($T \ge 6d$):** iguala os FLOPs das projeções em $T = 6d = 24{,}576$ tokens no Llama 3 8B ($d = 4{,}096$).

<!--en:04d9fdad-->
::: {.slide title="Verificando C ≈ 6ND contra Contadores Exatos de Hardware" only="pytorch"}

<!--en:f795cc80-->
[Auditoria Empírica de FLOPs]{.kicker}

<!--en:6eebfcbf-->
Medir um passo completo direto + reverso de `gpt(256, act='gelu')` em um lote $(64, 128)$ ($D_{\text{step}} = 8{,}192$ tokens) com `FlopCounterMode` confirma a dedução analítica:

<!--en:447e8b6d-->
A contagem exata de FLOPs de multiplicações matriciais resulta em **$1.082 \times 6 N D$**, coincidindo até a terceira casa decimal com $1 + \frac{4 L T d}{2 N} = 1.082$, e a razão reversa/direta vale **$\mathbf{2.00}$** ($4 N D$ vs. $2 N D$).

<!--en:1bfbea00-->
::: {.slide title="Verificando C ≈ 6ND contra Contadores Exatos de Hardware" only="jax"}

<!--en:f795cc80-2-->
[Auditoria Empírica de FLOPs]{.kicker}

<!--en:83d14f1a-->
Medir um passo completo direto + reverso de `gpt(256, act='gelu')` em um lote $(64, 128)$ ($D_{\text{step}} = 8{,}192$ tokens) usando `cost_analysis()` do código HLO compilado confirma a dedução analítica:

<!--en:518ebe35-->
A análise de custo em HLO informa **$1.116 \times 6 N D$** e razão reversa/direta de **$2.06$**, alguns pontos percentuais acima da previsão para multiplicações matriciais $1 + \frac{4 L T d}{2 N} = 1.082$ e da razão $2$ ($4 N D$ vs. $2 N D$).

<!--en:25750c16-->
::: {.slide title="Um Estudo Empírico de Escala com 15 Modelos no WikiText-103"}

<!--en:e531ac0c-->
[Projeto da Grade de Escala]{.kicker}

<!--en:43d4b08f-->
Para observar na prática as leis de escala neurais, treinamos uma grade $5 \times 3$ de **15 GPTs em nível de bytes** cobrindo uma faixa de $43\times$ nos parâmetros fora dos embeddings $N$ e três orçamentos de dados $D$:

<!--en:7e8a068b-->
| Eixo experimental | Valores em nossa grade de 15 execuções | Escopo e finalidade |

<!--en:bdfc8c0d-->
| **5 tamanhos de modelo `(d, L, H)`** | `(96, 3, 4)`, `(128, 3, 4)`, `(192, 4, 6)`, `(256, 6, 8)`, `(384, 8, 8)` | $N \in [0.33\text{M},\; 14.16\text{M}]$ parâmetros nos blocos (amplitude de $43\times$) |

<!--en:b44b3ffd-->
| **3 orçamentos de passos ($s$ passos)** | $500$, $1{,}000$, $2{,}000$ passos ($8{,}192$ bytes/passo) | $D \in \{4.1\text{M},\; 8.2\text{M},\; 16.4\text{M}\}$ bytes ($\le 6\%$ do corpus de $270\text{M}$) |

<!--en:0844045d-->
| **LR de pico escalada pela largura** | $\eta_{\max}(d) = 2 \times 10^{-3} \cdot (256 / d)$ | A taxa ótima do AdamW escala inversamente com a largura $d$ |

<!--en:d94ec85a-->
| **Horizonte de cosseno ajustado** | Aquecimento $\max(100, s/10)$, decaimento a $0$ no passo $s$ | Cada execução é avaliada ao final de seu próprio cronograma completo |

<!--en:c95a1b47-->
::: {.slide title="Armadilha: Horizontes Fixos Distorcem os Expoentes de Escala"}

<!--en:80b628f4-->
[Armadilha de Metodologia Experimental]{.kicker}

<!--en:2db1feaa-->
- **A correção de Hoffmann et al. (2022) a Kaplan et al. (2020):** em um único cronograma de cosseno de $2{,}000$ passos, a taxa de aprendizado no passo $500$ ainda está perto do pico ($\eta_{500} \approx 0.9\,\eta_{\max}$).

<!--en:46964393-->
- **Viés sistemático contra orçamentos curtos:** ler pontos de verificação intermediários de um cronograma ainda não decaído infla artificialmente a perda das execuções curtas, fazendo tokens extras $D$ parecerem menos valiosos do que parâmetros extras $N$.

<!--en:9b405c36-->
::: {.slide title="Resultados da Grade: Retornos Decrescentes ao Escalar Apenas N"}

<!--en:3819a9f6-->
[Superfície Empírica de Escala]{.kicker}

<!--en:96a546c8-->
- **Aumentando $N$ com $D$ fixo:** triplicar o tamanho do modelo de $0.59\text{M} \to 1.77\text{M}$ reduz a perda em $0.05\text{--}0.09\text{ nats}$, enquanto triplicar de $4.72\text{M} \to 14.16\text{M}$ ganha apenas $0.02\text{--}0.04\text{ nats}$ porque $500\text{--}2{,}000$ passos deixam o modelo de $14.16\text{M}$ carente de dados.

<!--en:c6ff6572-->
- **Aumentando $D$ com $N$ fixo:** quadruplicar os tokens ($4.1\text{M} \to 16.4\text{M}$) reduz a perda de validação em **$0.20\text{--}0.27\text{ nats}$** em todos os tamanhos de modelo.

<!--en:dc0bfcc0-->
::: {.slide title="Contrapartida IsoFLOP: Modelos Menores Treinados por Mais Tempo Vencem"}

<!--en:cc89a756-->
[A Fronteira de Pareto em Computação]{.kicker}

<!--en:4a2a1b2c-->
- **Traçando as 15 execuções contra o total de FLOPs $C = 6 N D$:** onde curvas de diferentes tamanhos de modelo se sobrepõem em computação $C$, o **modelo menor treinado em mais tokens** atinge consistentemente menor perda de validação.

<!--en:e41fb840-->
- **Comparação concreta IsoFLOP:**
  - $N = 14.16\text{M}$ em $D = 4.1\text{M}$ ($C = 3.5 \times 10^{14}$): **$1.42\text{ nats}$**
  - $N = 4.72\text{M}$ em $D = 8.2\text{M}$ ($C = 2.3 \times 10^{14}$): **$1.34\text{ nats}$**
  - $N = 1.77\text{M}$ em $D = 16.4\text{M}$ ($C = 1.7 \times 10^{14}$): **$1.29\text{ nats}$** (menor perda com *metade* dos FLOPs).

<!--en:aa7ee6b2-->
::: {.slide title="A Lei Paramétrica de Escala de Chinchilla"}

<!--en:ad7f80de-->
[Superfície Paramétrica de Perda]{.kicker}

<!--en:87174072-->
- Hoffmann et al. (2022) decompõem a perda de validação $\mathcal{L}(N, D)$ em três termos aditivos:
  $$\mathcal{L}(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

<!--en:d00ebf57-->
- **Piso de entropia ($L_\infty \approx 1.7\text{--}1.8$):** entropia irredutível da linguagem natural.

<!--en:c0b133b6-->
- **Capacidade do modelo ($A / N^\alpha$) e amostra de dados ($B / D^\beta$):** penalidades em lei de potência com $\alpha \approx 0.35, \beta \approx 0.37$.

<!--en:65d4d0d7-->
::: {.slide title="Deduzindo a Divisão Ótima em Computação N*(C) e D*(C)"}

<!--en:96ee8bde-->
[Otimização com Restrição]{.kicker}

<!--en:6a370cef-->
Para minimizar $\mathcal{L}(N, D)$ sujeita a um orçamento fixo de computação $C = 6 N D$, substitua $D = C / (6N)$ em $\mathcal{L}(N, C/(6N))$ e iguale a derivada em relação a $N$ a zero:

<!--en:73fcc85d-->
- **Igualando retornos marginais ($\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$):** no ótimo de computação, as penalidades de modelo finito e de dados finitos diminuem em taxas proporcionais:
  $$N^*(C) = G\left(\frac{C}{6}\right)^a, \qquad D^*(C) = G^{-1}\left(\frac{C}{6}\right)^b$$
  em que $a = \frac{\beta}{\alpha + \beta}$, $b = \frac{\alpha}{\alpha + \beta}$ e $G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$.

<!--en:293c5ae9-->
- **Escala igualitária ($a \approx b \approx 0.5$):** como $\alpha \approx \beta$, escalar a computação $C$ em $100\times$ escala **tanto $N^*$ quanto $D^*$ em $\sim 10\times$**.

<!--en:837229fa-->
::: {.slide title="Curvas IsoFLOP e o Caminho Ótimo em Computação"}

<!--en:9914b045-->
[Intuição Geométrica]{.kicker}

<!--en:8e4846b4-->
- **Retas de orçamento IsoFLOP (tracejadas, inclinação $-1$ em eixos log–log):** retas de computação constante de treinamento $C = 6 N D$.

<!--en:8c24a580-->
- **Crista ótima em computação (reta laranja, inclinação $\approx +1$):** conecta os pontos de tangência $(N^*(C), D^*(C))$ nos quais cada reta de orçamento toca a menor curva de nível de perda possível.

<!--en:a3700fa1-->
- **A regra de 20 tokens por parâmetro:** ao longo do caminho laranja, $D^* / N^* \approx 20$ tokens por parâmetro (`Chinchilla` 70B em $1.4\text{T}$ de tokens).

<!--en:bc13df1d-->
::: {.slide title="Curvas IsoFLOP e o Caminho Ótimo em Computação (cont.)"}

<!--en:9914b045-2-->
[Intuição Geométrica]{.kicker}

<!--en:6c12c439-->
Avaliando o ótimo em forma fechada $N^*(C), D^*(C)$ para dois ajustes publicados no orçamento do Chinchilla $C = 5.76 \times 10^{23}$ FLOPs:

<!--en:9569ad11-->
::: {.slide title="Reconciliando Kaplan (2020) vs. Chinchilla (2022)"}

<!--en:13b166b0-->
[Por Que os Expoentes Mudaram]{.kicker}

<!--en:f3ded24d-->
- **Kaplan et al. (2020):** encontraram $N^* \propto C^{0.73}, D^* \propto C^{0.27}$ ao ler perdas intermediárias em cronogramas de LR não decaídos e omitir parâmetros de embeddings $V d$.

<!--en:019278e0-->
- **Chinchilla (2022) e replicações:** ajustar o horizonte de decaimento por cosseno a cada orçamento $s$ e contabilizar parâmetros e FLOPs totais fornece $N^* \propto C^{0.50}, D^* \propto C^{0.50}$ ($D^* / N^* \approx 20$).

<!--en:d0c703e0-->
::: {.slide title="Por Que Modelos em Produção Treinam Muito Além da Razão de Chinchilla"}

<!--en:acef1204-->
[Escala Consciente da Inferência]{.kicker}

<!--en:b34a3f48-->
Observe onde se posicionam modelos recentes de pesos abertos em relação ao seu ótimo de pré-treinamento segundo Chinchilla:

<!--en:4f730c05-->
- **Chinchilla otimiza apenas o custo de pré-treinamento ($6 N D$):** atribui **custo zero** aos FLOPs de inferência ($2 N$ por token gerado) e à VRAM gasta servindo o modelo após o lançamento.

<!--en:f49b6d65-->
- **Curvas de perda rasas perto do ótimo:** treinar o `Llama 3 8B` em $15\text{T}$ de tokens ($1{,}875\text{ tokens/param}$, $0.10\times$ o tamanho ótimo de Chinchilla para esse orçamento) paga apenas $+0.054\text{ nats}$ em relação a um modelo ótimo segundo Chinchilla de $\sim 80\text{B}$, ao mesmo tempo em que torna **cada token de inferência $\sim 10\times$ mais barato** de gerar.

<!--en:8f110e0c-->
::: {.slide title="Computação na Vida Útil: Equilibrando Pré-Treinamento e Serviço"}

<!--en:ffcf5006-->
[Custo Total de Propriedade]{.kicker}

<!--en:dc1a06a2-->
- A computação total ao longo da vida útil sobre $D$ tokens de treinamento e $D_{\text{inf}}$ tokens gerados na inferência é:
  $$C_{\mathrm{lifetime}}(N, D) = 6 N D + 2 N D_{\mathrm{inf}}$$

<!--en:f82da7cc-->
- **Limiar de retorno para o Llama 3 8B ($D = 15\text{T}$) vs. um modelo Chinchilla de 34B com mesma perda:** os $5.9 \times 10^{23}$ FLOPs extras de treinamento inicial economizam $5.2 \times 10^{10}\text{ FLOPs}$ por token gerado, pagando-se após **$D_{\text{inf}} \approx 11.3\text{T}$ de tokens de inferência**.

<!--en:3fd13d7a-->
::: {.slide title="Teste de Conceitos: Contabilidade de FLOPs e Alocação de Orçamento"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:025f4585-->
Teste seu domínio das leis de escala com três cálculos:

<!--en:684dcdda-->
1. **Computação e correção de atenção no GPT-2 Small:** o GPT-2 Small tem $N = 124\text{M}$ de parâmetros totais ($d = 768$) e foi treinado em cerca de $D = 10\text{B}$ de tokens em comprimento de contexto $T = 1{,}024$. Estime seus FLOPs de treinamento $6ND$ e a correção relativa das pontuações de atenção $T / (6d)$.

<!--en:26099519-->
2. **Expansão de 100× no orçamento de computação:** se um laboratório aumenta seu orçamento de computação de pré-treinamento $C$ em $100\times$ (de $10^{23}$ para $10^{25}\text{ FLOPs}$), por quais fatores deve escalar os parâmetros do modelo $N^*$ e os tokens de treinamento $D^*$ para permanecer no caminho ótimo de Chinchilla ($a \approx b \approx 0.5$)?

<!--en:86abd34e-->
3. **Checkpointing de ativações ($8ND$):** o *checkpointing* completo de ativações por bloco recalcula a passagem direta ($2ND$) uma vez durante a retropropagação ($4ND$). Como isso altera a fórmula do custo de treinamento por token?

<!--en:557b98b6-->
**Respostas:**

<!--en:8f73aac5-->
1. **$C \approx 6 \times (1.24 \times 10^8) \times 10^{10} \approx \mathbf{7.4 \times 10^{18}\text{ FLOPs}}$**, e o termo de atenção acrescenta $T / (6d) = 1024 / (6 \times 768) \approx \mathbf{22.2\%}$ sobre as projeções lineares.

<!--en:59176b1f-->
2. Tanto $N^*$ quanto $D^*$ escalam por **$100^{0.5} = \mathbf{10\times}$**, mantendo invariante a razão $D^* / N^* \approx 20$ tokens por parâmetro.

<!--en:055a1c49-->
3. A computação total de treinamento aumenta em $33\%$, passando de $C \approx 6 N D$ para **$C \approx (2 + 2 + 4) N D = \mathbf{8 N D}$**, em troca de memória de ativações $O(1)$ por camada.

<!--en:e3222d32-->
::: {.slide title="Resumo: Leis de Escala de Parâmetros, FLOPs e Chinchilla"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:8702d295-->
| Lei / grandeza | Fórmula | Significado prático e regra de bolso |

<!--en:e6dac5e6-->
| **Parâmetros nos blocos** | $N \approx 12 L d^2$ ($4 L d^2$ atenção $+ 8 L d^2$ FFN) | Exato dentro de $<1\%$ para modelos densos; somar $V d$ dos embeddings compartilhados |

<!--en:a9c049c2-->
| **FLOPs de treinamento** | $C \approx 6 N D \cdot \bigl(1 + \frac{T}{6d}\bigr)$ | $2ND$ direta $+ 4ND$ reversa; a atenção só domina quando $T \gtrsim 6d$ |

<!--en:9d4de3d2-->
| **Superfície de Chinchilla** | $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ | Decomposição aditiva em piso de entropia, erro de capacidade e erro de dados |

<!--en:02db57ea-->
| **Divisão ótima em computação** | $N^*(C) \propto C^{\frac{\beta}{\alpha+\beta}} \approx C^{0.5},\; D^*(C) \propto C^{0.5}$ | Escalar $N$ e $D$ igualmente com $\sqrt{C}$; manter $D^* / N^* \approx 20\text{ tokens/param}$ |

<!--en:93494dbf-->
| **Deslocamento para inferência** | Minimizar $6 N D + 2 N D_{\text{inf}}$ sobre $\mathcal{L}(N,D)=\mathcal{L}_0$ | Treinar modelos menores por $200\text{--}2{,}000\text{ tokens/param}$ para cortar o custo de serviço |

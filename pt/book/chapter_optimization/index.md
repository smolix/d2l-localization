<!--en:5ef9f633-->
# Algoritmos de Otimização

<!--en:267e3a3d-->
Todas as redes profundas nos capítulos anteriores foram treinadas com uma receita padrão — como o SGD em minilotes com momento $0.9$, ou o AdamW com aquecimento linear e decaimento por cosseno (:numref:`sec_training_recipes`). Quando uma execução de treinamento diverge para `nan`, reduzimos a taxa de aprendizado; quando o progresso estagna, ajustamos o cronograma ou o tamanho de lote. Este capítulo abre a caixa-preta do otimizador para responder a três perguntas práticas: o que determina a maior taxa de aprendizado segura e a velocidade de convergência abaixo dela, como cada componente de uma receita moderna de treinamento remodela o passo de atualização e como esses hiperparâmetros devem escalar à medida que os modelos e os tamanhos de lote crescem?

<!--en:a1cfb999-->
A própria descida de gradiente antecede a computação moderna: Augustin-Louis Cauchy a propôs em 1847 para calcular órbitas planetárias e, em 1951, Herbert Robbins e Sutton Monro analisaram a busca de raízes sob observações ruidosas com tamanhos de passo decrescentes. Tanto nos cenários clássicos quanto nos modernos, dois obstáculos fundamentais limitam qualquer otimizador baseado em gradiente:

<!--en:20853ff6-->
1. **Mau condicionamento (curvatura desigual):** quando a superfície de perda curva-se acentuadamente em algumas direções e suavemente em outras, uma taxa de aprendizado pequena o bastante para permanecer estável na direção mais íngreme avança com lentidão penosa ao longo das direções mais planas.

<!--en:6d77785d-->
2. **Ruído do gradiente:** como os gradientes são estimados a partir de minilotes finitos em vez do conjunto de dados completo, toda atualização carrega variância de amostragem que impede iteradas com passo constante de se acomodarem em um mínimo.

<!--en:7f987165-->
![Os dois obstáculos em um vale cuja curvatura transversal é $20$ vezes maior do que a longitudinal ($\kappa = 20$). Esquerda: a descida de gradiente ziguezagueia na direção íngreme e rasteja ao longo da direção plana. Direita: com gradientes ruidosos e tamanho de passo constante, as iteradas alcançam o mínimo mas nunca se acomodam; elas vagam dentro de uma bola de ruído (elipse tracejada: dois desvios padrão).](../img/mdl-opt-two-obstacles.svg)

<!--en:2eb95fef-->
A :numref:`fig_opt_two_obstacles` ilustra ambos os obstáculos no mesmo vale bidimensional. Cada escolha de projeto em um otimizador moderno ataca um deles por meio de três alavancas:

<!--en:02b01f48-->
* **Direção do passo:** o momento (:numref:`sec_momentum`), métodos adaptativos por coordenada como o Adam e o AdamW (:numref:`sec_adam`), e métodos ortogonalizados em nível matricial como o Muon (:numref:`sec_muon`) substituem o gradiente bruto por uma direção pré-condicionada ou suavizada que percorre mais rapidamente vales mal condicionados.

<!--en:26068e71-->
* **Cronograma do tamanho de passo:** o aquecimento da taxa de aprendizado, o decaimento linear ou por cosseno e os cronogramas aquecimento–estável–decaimento (WSD) (:numref:`sec_scheduler`) equilibram a contrapartida entre deslocamento inicial rápido e baixo ruído final.

<!--en:52fc5741-->
* **Tamanho do minilote e escalonamento:** o tamanho crítico de lote (:numref:`sec_batch_size`) determina quando minilotes maiores deixam de reduzir o número de passos de otimização, enquanto a Parametrização de Atualização Máxima ($\mu\text{P}$, :numref:`sec_scaling`) permite que taxas de aprendizado ajustadas em um pequeno modelo substituto transfiram-se diretamente para redes muito mais largas.

<!--en:30161f0b-->
Desenvolvemos cada método combinando um modelo analítico (um vale quadrático bidimensional com número de condicionamento $\kappa = 20$) com medições empíricas sistemáticas em dois benchmarks de redes neurais introduzidos na :numref:`sec_test_models`: o classificador convolucional `FashionCNN` e o modelo de linguagem Transformer em nível de bytes `TinyLM`. Por fim, a :numref:`sec_practice` reúne corte de gradiente, média de pesos e escalonamento de hiperparâmetros em um protocolo de ponta a ponta para configurar e diagnosticar execuções de treinamento em grande escala.

<!--en:4583ac54-->
Este capítulo pressupõe familiaridade com gradientes, autovalores de matrizes simétricas e o SGD básico em minilotes (:numref:`subsec_linear-regression-minibatch-sgd`). Apresentamos deduções concisas onde elas orientam diretamente escolhas de hiperparâmetros e remetemos demonstrações matemáticas mais longas para o :numref:`chap_mdl-optimization`. Referências comentadas a livros-texto, artigos e manuais práticos estão reunidas na :numref:`sec_optimization-further-reading`.

<!--en:544e580a-->
Algoritmos de Otimização: Geometria, Estocasticidade e Escalonamento<br>**mau condicionamento · ruído do gradiente · momento · AdamW e Muon · cronogramas · tamanho crítico de lote · μP**

<!--en:1ff56a59-->
::: {.slide title="Dois Obstáculos Limitam Todo Otimizador no Aprendizado Profundo"}

<!--en:acc8203e-->
[O Problema Central]{.kicker}

<!--en:b9b351be-->
- **Obstáculo 1 — Mau condicionamento ($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$):**
  - Em $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4, \kappa = 20$), a estabilidade ao longo de $x_2$ limita $\eta < 2/\lambda_2 = 0.5$, forçando $x_1$ a contrair $<10\%$ por passo ($47$ passos até $1\%$ de erro).

<!--en:550499f4-->
- **Obstáculo 2 — Ruído do gradiente em minilotes ($\operatorname{tr}(\boldsymbol{\Sigma})/b$):**
  - Amostrar $b$ exemplos aprisiona iteradas com taxa constante dentro de uma **bola de ruído** estacionária de variância $\eta\sigma^2 / (2\lambda b)$.

<!--en:26dd0777-->
- **Tese do capítulo:** cada alavanca dos otimizadores modernos ataca um desses dois gargalos.

<!--en:bdab91cc-->
::: {.slide title="Três Alavancas de Projeto de uma Receita Moderna de Treinamento"}

<!--en:49387932-->
[Estrutura Arquitetural]{.kicker}

<!--en:80315afc-->
- **1. Direção do passo e pré-condicionamento (§§{sec_momentum}–§{num:sec_muon}):**
  - Substitua $-\nabla f(\mathbf{x})$ pela velocidade do momento ($\mathbf{v}_t$), pela normalização RMS por coordenada (AdamW) ou pela ortogonalização espectral ($\mathbf{U}\mathbf{V}^\top$, Muon).

<!--en:d4d47dfd-->
- **2. Cronograma do tamanho de passo $\eta_t$ (§{sec_scheduler}):**
  - Eleve $\eta_t$ em rampa no aquecimento para manter-se abaixo de $2/\eta_0$, preserve um alto orçamento de deslocamento $B_T = \sum_t \eta_t$ e reduza $\eta_T \to 0$.

<!--en:347a23e7-->
- **3. Tamanho de lote, escalonamento de largura e salvaguardas (§§{sec_batch_size}–§{num:sec_practice}):**
  - Alinhe $b$ a $b_{\text{noise}}$, transfira taxas entre larguras via $\mu\text{P}$ ($\eta/m$) e proteja com corte por norma global e EMA dos pesos.

<!--en:af68ee7b-->
::: {.slide title="De Modelos Analíticos Exatos a Benchmarks Neurais"}

<!--en:b7a658bf-->
[Metodologia Pedagógica]{.kicker}

<!--en:be94bbbe-->
- **Modelos quadráticos analíticos e dados lineares (§§{sec_gd}–§{num:sec_sgd}):**
  - Resolvem tetos exatos de estabilidade, amortecimento crítico $\sqrt{\kappa}$ e excesso de perda $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ no vale com $\kappa=20$ e no conjunto de dados de aerofólio da NASA ($n=1{,}500, d=6$).

<!--en:8cabdac7-->
- **Duas redes neurais complementares (§§{sec_test_models}–§{num:sec_practice}):**
  - **`FashionCNN` ($421\text{K}$ parâmetros):** classificação de imagens em múltiplas épocas ($8.5$ épocas em $2{,}000$ passos com $b = 256$) com acurácia em conjunto de teste retido.
  - **`TinyLM` ($471\text{K}$ / $3.3\text{M}$ parâmetros):** um Transformer em nível de bytes de passagem única no WikiText-103 (dispersão de $40\times$ nos gradientes entre camadas).

<!--en:5ce1636c-->
::: {.slide title="Roteiro do Capítulo §{num:chap_optimization}: Seções e Invariantes Centrais"}

<!--en:d1861b99-->
[Mapa do Capítulo]{.kicker}

<!--en:6dc634f1-->
- **Fundamentos e benchmarks (§§{sec_gd}–§{num:sec_test_models}):**
  - Estabilidade $\eta < 2/\lambda_{\max}$, limiar de estabilidade $\lambda_{\max} \approx 2/\eta$, bola de ruído $\frac{\eta\sigma^2}{2\lambda b}$, marcos de referência e limiares de $3\times$ entre múltiplas sementes.

<!--en:46a6adb8-->
- **Direções pré-condicionadas (§§{sec_momentum}–§{num:sec_muon}):**
  - Momento $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$ ($O(\sqrt{\kappa})$), escala de tempo do AdamW $\tau = \frac{1}{\eta\lambda}$ e ortogonalização de Newton–Schulz em 5 passos do Muon $-\eta\mathbf{U}\mathbf{V}^\top$.

<!--en:4f271e46-->
- **Cronogramas, escalonamento e operação (§§{sec_scheduler}–§{num:sec_practice}):**
  - Aquecimento + orçamento WSD/cosseno $B_T$, tamanho crítico de lote $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$, taxa oculta $\eta/m$ em $\mu\text{P}$, corte ($\theta=1$) e EMA dos pesos.

<!--en:223f6751-->
::: {.slide title="Como Navegar pelo Capítulo §{num:chap_optimization} e pelo Apêndice de Matemática"}

<!--en:123f19cf-->
[Guia de Estudo]{.kicker}

<!--en:70b0b512-->
- **Sequência essencial para a prática (§{sec_gd}–§{sec_adam}, §{sec_scheduler}–§{sec_batch_size}, §{sec_practice}):**
  - Domine os dois gargalos (**§{sec_gd}–§{sec_sgd}**), a avaliação experimental (**§{sec_test_models}**), o momento e o AdamW (**§{sec_momentum}–§{sec_adam}**), os cronogramas de taxa de aprendizado (**§{sec_scheduler}**), o tamanho crítico de lote (**§{sec_batch_size}**) e os diagnósticos em produção (**§{sec_practice}**).

<!--en:3da22afa-->
- **Escalonamento avançado e métodos matriciais (§{sec_muon}, §{sec_scaling}):**
  - Estude a **§{sec_muon} (Muon)** para descida mais íngreme sob norma espectral via polinômios de Newton–Schulz e a **§{sec_scaling} (Escalonando Modelos)** para transferência zero-shot da taxa de aprendizado entre larguras via $\mu\text{P}$.

<!--en:5b1bf5f3-->
- **Conexão com capítulos seguintes e demonstrações:**
  - `TinyLM`, seu carregador de bytes do WikiText-103 e seu arcabouço de AdamW/cronogramas retornam nos capítulos sobre Atenção, Transformers, Modelos de Espaço de Estados e Desempenho.
  - Deduções concisas que orientam diretamente escolhas de hiperparâmetros aparecem no próprio texto; demonstrações completas de convergência e análise convexa encontram-se no **Capítulo §{num:chap_mdl-optimization} (*Matemática para Aprendizado Profundo: Otimização*)**.

<!--en:f508964c-->
**A seguir (§{sec_gd} Paisagens e Descida de Gradiente):** como a curvatura direcional e o número de condicionamento $\kappa = \lambda_{\max}/\lambda_{\min}$ determinam o maior tamanho de passo estável e o limiar de estabilidade.

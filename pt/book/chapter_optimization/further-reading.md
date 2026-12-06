<!--en:7902ddfd-->
# Leitura Complementar

<!--en:c6951c42-->
Esta seção reúne livros-texto fundamentais, artigos de revisão e pesquisas recentes que estendem os métodos deste capítulo. As demonstrações matemáticas das taxas de convergência citadas no texto encontram-se no :numref:`chap_mdl-optimization` (com referências teóricas adicionais na :numref:`sec_mdl-optimization-further-reading`), a otimização automatizada de hiperparâmetros é abordada no :numref:`chap_hyperopt` e sistemas distribuídos de treinamento em múltiplos dispositivos são abordados no :numref:`chap_performance`.

<!--en:7e6a74bc-->
## Livros-Texto Fundamentais, Revisões e Guias Práticos

<!--en:af678677-->
* **Otimização convexa e numérica:** :citet:`Boyd.Vandenberghe.2004` (*[Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)*) é a referência padrão para condicionamento, descida de gradiente, método de Newton (:numref:`sec_gd`) e descida mais íngreme sob normas gerais (:numref:`sec_muon`). :citet:`Nocedal.Wright.2006` (*Numerical Optimization*) oferece um tratamento abrangente dos métodos de Newton, quase-Newton, busca linear e regiões de confiança.

<!--en:06a2b213-->
* **Otimização estocástica:** :citet:`Bottou.Curtis.Nocedal.2018` (*[Optimization Methods for Large-Scale Machine Learning](https://arxiv.org/abs/1606.04838)*) revisa bolas de ruído de gradiente estocástico, decaimento do tamanho de passo (:numref:`sec_sgd`) e redução de variância.

<!--en:982305cd-->
* **Guias interativos e manuais práticos:** *[Why Momentum Really Works](https://distill.pub/2017/momentum/)*, de Gabriel Goh (Distill, 2017), traz visualizações interativas do amortecimento crítico e da lei de aceleração por $\sqrt{\kappa}$ (:numref:`sec_momentum`); *[Deriving Muon](https://jeremybernste.in/writing/deriving-muon)*, de Jeremy Bernstein, e :citet:`Bernstein.Newhouse.2024` unificam a descida mais íngreme sobre bolas normadas (:numref:`sec_muon`); o *[Practitioner's Guide to Maximal Update Parameterization](https://blog.eleuther.ai/mutransfer/)*, da EleutherAI, detalha as verificações de coordenadas de $\mu\text{P}$ (:numref:`sec_scaling`); e o *[Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)*, do Google Research :cite:`Godbole.Dahl.Gilmer.ea.2023`, formaliza a distinção entre hiperparâmetros científicos, de incômodo e fixos utilizada ao longo da :numref:`sec_test_models` e da :numref:`sec_practice`.

<!--en:efa04b17-->
## A Superfície de Perda

<!--en:d26423de-->
### Visualizando Paisagens de Perda de Alta Dimensão e Conectividade entre Modos

<!--en:522ac3f4-->
Cortes transversais de baixa dimensão das superfícies de perda de redes neurais podem ser enganosos, a menos que as direções de perturbação sejam normalizadas filtro por filtro para remover invariâncias de escala por homogeneidade positiva ($c\,\mathbf{W}_1$ e $c^{-1}\mathbf{W}_2$ calculam a mesma rede ReLU). Usando fatias normalizadas por filtro, :citet:`Li.Xu.Taylor.ea.2018` mostraram que conexões residuais (:numref:`sec_resnet`) transformam superfícies irregulares e não convexas em bacias suaves.

<!--en:2382e906-->
Embora a interpolação linear entre duas redes treinadas independentemente atravesse uma barreira de perda elevada, :citet:`Garipov.Izmailov.Podoprikhin.ea.2018` e :citet:`Draxler.Veschgini.Salmhofer.ea.2018` descobriram a **conectividade entre modos**: curvas lineares por partes simples com uma única dobra conectam mínimos independentes ao longo de caminhos de perda de treinamento e de teste uniformemente baixa. :citet:`Entezari.Sedghi.Saukh.ea.2022` e :citet:`Ainsworth.Hayase.Srinivasa.2023` demonstraram que, após alinhar unidades ocultas por simetria de permutação (:numref:`sec_gd`), a barreira linear entre redes largas praticamente desaparece.

<!--en:47554bb1-->
### Mínimos Planos e Minimização Sensível à Nitidez (SAM)

<!--en:d8f23678-->
Motivada pela hipótese de que mínimos mais planos generalizam melhor, a **minimização sensível à nitidez** (**SAM**, :cite:`Foret.Kleiner.Mobahi.ea.2021`) minimiza a perda de pior caso dentro de uma bola $\ell_2$ em torno dos pesos correntes executando um passo de perturbação por subida de gradiente antes de avaliar o gradiente de descida (ao custo de $2\times$ mais avaliações de gradiente por atualização). Observe, contudo, que a nitidez bruta da hessiana não é invariante à reparametrização entre camadas :cite:`Dinh.Pascanu.Bengio.ea.2017`.

<!--en:afb51542-->
## Métodos Clássicos de Segunda Ordem e com Redução de Variância

<!--en:31c92eb8-->
### Métodos Quase-Newton, Busca Linear e Regiões de Confiança

<!--en:e5c00a49-->
Os **métodos quase-Newton** aproximam a hessiana inversa $\mathbf{H}^{-1}$ a partir de pares secantes sucessivos $(\mathbf{x}_{t+1} - \mathbf{x}_t, \mathbf{g}_{t+1} - \mathbf{g}_t)$ usando apenas gradientes de primeira ordem. O BFGS de memória limitada (**L-BFGS**, :citet:`Liu.Nocedal.1989`) armazena os $m$ pares mais recentes em memória $O(md)$ e é o método de escolha para problemas suaves determinísticos (:numref:`subsec_mdl-quasi-newton`), embora seja sensível às diferenças de gradiente entre minilotes. A **busca linear** (escolhendo $\eta_t$ dinamicamente via testes de decréscimo suficiente de Armijo) e os **métodos de região de confiança** (:numref:`subsec_mdl-trust-region`; veja :citet:`Kovalev.2025` para uma análise de região de confiança do Muon) também se destacam em otimização determinística.

<!--en:332f8348-->
### Métodos de Newton Livres da Hessiana e Livres de Selas

<!--en:77d9f5b1-->
Para aplicar métodos de segunda ordem a redes profundas sem formar a hessiana $d \times d$, a **otimização livre da hessiana** :cite:`Martens.2010` resolve $\mathbf{H}\mathbf{d} = -\mathbf{g}$ aproximadamente por gradientes conjugados usando produtos hessiana–vetor (:numref:`subsec_mdl-hvp`) sobre a matriz semidefinida positiva de Gauss–Newton, enquanto o método **Newton livre de selas** :cite:`Dauphin.Pascanu.Gulcehre.ea.2014` pré-condiciona via $|\mathbf{H}|^{-1}$ em um subespaço de Krylov de baixa dimensão para que direções de curvatura negativa repilam as iteradas em vez de atraí-las.

<!--en:c6c4d065-->
### Taxas de Convergência Estocástica e Redução de Variância

<!--en:13a971b4-->
Para objetivos convexos gerais, o SGD em minilotes atinge a taxa ótima minimax $O(1/\sqrt{T})$ :cite:`Nemirovski.Yudin.1983` (:numref:`subsec_mdl-fixed-budget-rates`), enquanto em objetivos suaves não convexos garante $\min_{t \le T} \mathbb{E}[\|\nabla f(\mathbf{x}_t)\|^2] = O(1/\sqrt{T})$ :cite:`Ghadimi.Lan.2013` (:numref:`subsec_mdl-nonconvex-sgd`). A média de iteradas de Polyak–Ruppert :cite:`Polyak.Juditsky.1992` alcança covariância assintótica ótima (:numref:`subsec_practice-weight-averaging`). Em conjuntos de dados finitos, o **SVRG** :cite:`Johnson.Zhang.2013` (:numref:`sec_mdl-variance-reduction`) elimina a bola estacionária de ruído por meio de variáveis de controle periódicas no conjunto completo, embora o aumento de dados e a rápida mudança das características limitem sua eficácia no aprendizado profundo.

<!--en:50312ace-->
## Otimizadores Matriciais e Estruturais

<!--en:97ac58c1-->
* **Gradiente natural, K-FAC e SOAP:** o **gradiente natural** :cite:`Amari.1998` pré-condiciona atualizações pela inversa da matriz de informação de Fisher a fim de medir comprimentos de passo no espaço de distribuições de saída. O **K-FAC** :cite:`Martens.Grosse.2015` aproxima blocos de Fisher por camada como produtos de Kronecker entre covariâncias de entrada e covariâncias de gradientes de saída (:numref:`subsec_mdl-preconditioning-ladder`), enquanto o **SOAP** :cite:`Vyas.Morwani.Zhao.ea.2024` executa o Adam na autobase dos pré-condicionadores esquerdo e direito do Shampoo :cite:`Gupta.Koren.Singer.2018`.

<!--en:5efd2c20-->
* **Compreendendo e escalonando o Muon:** :citet:`Wang.Zhang.Li.ea.2025` atribuem a aceleração do Muon sobre o AdamW às projeções de memória associativa (matrizes de valor/saída da atenção e do MLP) em características de cauda, espelhando a vantagem do Adam sobre o SGD em tokens raros :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`, enquanto :citet:`Shah.Polloreno.Stratos.ea.2025` constatam que o Muon permanece eficiente em dados em tamanhos de lote maiores do que o AdamW. O **Scion** :cite:`Pethick.Xie.Antonakopoulos.ea.2025` estende a descida mais íngreme sob norma de operador a todas as camadas (incluindo embeddings e cabeças de leitura) sem recorrer ao AdamW.

<!--en:88a4ea64-->
* **Ortogonalização eficiente e distribuída:** o **Polar Express** :cite:`Amsel.Persson.Musco.ea.2026` e :citet:`Cesista.You.Jordan.2025` otimizam coeficientes polinomiais de Newton–Schulz por passo (:numref:`fig_opt_ns_maps`), :citet:`Kim.Oh.2026` analisam a convergência sob ortogonalização inexata de $q$ passos, e o **Dion** :cite:`Ahn.Xu.Abreu.ea.2025` ortogonaliza aproximações de momento de posto baixo para reduzir a comunicação entre dispositivos no treinamento particionado.

<!--en:aa166138-->
## Cronogramas, Média de Pesos e Benchmarks de Grande Escala

<!--en:1080d580-->
* **Reinícios quentes, otimização sem cronograma e sopas de modelos:** o recozimento por cosseno foi originalmente introduzido com reinícios quentes periódicos (**SGDR**, :citet:`Loshchilov.Hutter.2016`), viabilizando **comitês de instantâneos** :cite:`Huang.Li.Pleiss.ea.2017` que tiram a média de predições ao longo de ciclos, enquanto as **sopas de modelos** :cite:`Wortsman.Ilharco.Gadre.ea.2022` tiram a média dos pesos de modelos ajustados a partir de uma inicialização compartilhada. O **SGD e AdamW sem cronograma** :cite:`Defazio.Yang.Mehta.ea.2024` eliminam horizontes predeterminados $T$ avaliando gradientes em uma interpolação entre a iterada viva e a média móvel das iteradas.

<!--en:13afdcce-->
* **Rampas de tamanho de lote e leis de escala:** :citet:`Malladi.Lyu.Panigrahi.ea.2022` deduzem regras completas de escalonamento por EDE para os momentos do Adam $(\beta_1, \beta_2, \epsilon)$ conforme o tamanho de lote cresce; :citet:`Zhang.Morwani.Vyas.ea.2024` e :citet:`Merrill.Arora.Groeneveld.ea.2025` mostram que o tamanho crítico de lote cresce principalmente com o total de tokens processados, e não com o tamanho do modelo; e :citet:`Dey.Gosal.Chen.ea.2023`, :citet:`Bi.Chen.Chen.ea.2024` e :citet:`Meta.2025` documentam a transferência de hiperparâmetros entre escalas em modelos de linguagem em produção.

<!--en:44a96548-->
* **Benchmarks e protocolos para otimizadores:** ganhos aparentes de novos otimizadores (como LARS/LAMB :cite:`You.Gitman.Ginsburg.2017` ou NorMuon :cite:`Li.Liu.Liang.ea.2026`) frequentemente diminuem ou desaparecem quando os hiperparâmetros de incômodo do baseline são ajustados com o mesmo esforço :cite:`Nado.Gilmer.Shallue.ea.2021,Schmidt.Schneider.Hennig.2021,Wen.Hall.Ma.ea.2025`. Benchmarks padronizados como **AlgoPerf** :cite:`Dahl.Schneider.Nado.ea.2023,Kasimbeg.Schneider.Eschenhagen.ea.2025`, suítes de avaliação de modelos de linguagem :cite:`Semenov.Pagliardini.Jaggi.2025` e a trilha de otimização do **NanoGPT speedrun** :cite:`Jordan.2024,Jordan.2026` impõem orçamentos explícitos de ajuste e limiares de significância estatística. Por fim, o **diário público de treinamento do OPT-175B** :cite:`zhang2022opt` oferece um registro dia a dia sem filtros de picos de perda no meio da execução, reversões para pontos de verificação e recuperação de falhas de hardware em grande escala.

<!--en:744960d2-->
[Discussões](https://d2l.discourse.group/t/36851)

<!--en:99f029dc-->
# Preliminares

<!--en:1c878d5c-->
Para se preparar para o seu mergulho no aprendizado profundo, você precisará de algumas habilidades essenciais de sobrevivência: (i) técnicas para armazenar e manipular dados multidimensionais na memória (:numref:`sec_ndarray`); (ii) ferramentas para ingerir e limpar dados tabulares a partir de arquivos brutos, com valores ausentes e campos categóricos de texto (:numref:`sec_pandas`); (iii) fluência nas operações de álgebra linear que transformam representações de alta dimensão e medem seu tamanho (:numref:`sec_linear-algebra`); (iv) cálculo diferencial para determinar em qual direção ajustar cada parâmetro a fim de reduzir uma função de perda (:numref:`sec_calculus`); (v) diferenciação automática para que o framework aplique a regra da cadeia por você ao longo de milhões de parâmetros (:numref:`sec_autograd`); e (vi) domínio prático de probabilidade e estatística, nossa linguagem principal para raciocinar sob incerteza e distinguir sinal genuíno de ruído amostral (:numref:`sec_prob`).

<!--en:b260a88f-->
O que o aprendizado profundo acrescenta à álgebra linear, ao cálculo e à probabilidade clássicos é *escala*: aplicamos essas ferramentas a milhões ou bilhões de variáveis, escala na qual o cálculo manual está fora de cogitação. Fazer isso apoia-se em dois pilares de software que todos os capítulos subsequentes tomam como garantidos: *bibliotecas de tensores*, que aplicam operações compiladas a arrays inteiros de números em paralelo em CPUs e GPUs, e *diferenciação automática*, que diferencia mecanicamente programas numéricos arbitrários.

<!--en:f80eaf99-->
Este capítulo oferece um curso intensivo rápido e prático sobre esses pré-requisitos. Se você já tem familiaridade com NumPy, álgebra linear e cálculo de múltiplas variáveis, pode passar rapidamente pelas partes conhecidas, embora ainda recomendemos ler a :numref:`sec_autograd` sobre diferenciação automática e a :numref:`sec_prob` sobre erros padrão e estimação estatística, pois os capítulos posteriores apoiam-se constantemente em ambas. Para uma fundamentação teórica mais profunda, com demonstrações e deduções completas, nosso apêndice *Matemática para Aprendizado Profundo* desenvolve em detalhes álgebra linear (:numref:`chap_mdl-linear-algebra`), cálculo (:numref:`chap_mdl-calculus`) e probabilidade e estatística (:numref:`chap_mdl-probability-statistics`).

<!--en:f95cd064-->
Fundamentos Matemáticos e Pilares de Software do Aprendizado Profundo<br>**tensores · pré-processamento de dados · álgebra linear · cálculo · diferenciação automática · probabilidade**

<!--en:6cf1b367-->
::: {.slide title="Por Que o Aprendizado Profundo Precisa de Dois Novos Pilares de Software"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:ae10ee56-->
- **A escala inviabiliza código escalar:** um lote de 256 imagens do Fashion-MNIST contém $200{,}704$ pixels; modelos fundacionais atualizam $10^9\text{--}10^{12}$ pesos por passo.

<!--en:a3dfb076-->
- **Pilar 1 — Kernels sobre tensores contíguos:** empacotam dados em buffers contínuos de RAM/VRAM e transformam lotes inteiros em unidades SIMD/GPU.

<!--en:4f0d8e66-->
- **Pilar 2 — Autograd em modo reverso:** registra o DAG de execução para obter todos os gradientes dos parâmetros $\nabla_{\mathbf{w}} L$ em uma única varredura reversa.

<!--en:b7e16f22-->
- **Fundamento estatístico:** delimita a incerteza no conjunto de teste ($\sigma/\sqrt{n}$) e atualiza crenças pela regra de Bayes.

<!--en:0b98ef17-->
::: {.slide title="Anatomia de uma Iteração Completa de Aprendizado de Máquina"}

<!--en:23989a1a-->
[O Laço de Aprendizado]{.kicker}

<!--en:9a266d27-->
- **Dos dados aos tensores:** leia tabelas brutas, impute lacunas sem vazamento e empacote lotes em buffers contíguos `float32` / `bfloat16`.

<!--en:f26dd743-->
- **Passagem direta:** projete entradas em logits de classe via produtos matriciais em lote $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$.

<!--en:23471840-->
- **Perda e varredura reversa:** avalie a perda escalar $L$ e propague produtos vetor–jacobiana em sentido reverso para calcular $\nabla_{\mathbf{W}} L$.

<!--en:5ce4354d-->
- **Passo e avaliação estatística:** atualize os parâmetros e quantifique barras de erro em amostras finitas.

<!--en:1505df49-->
::: {.slide title="Exemplos Recorrentes Concretos que Ancoram Cada Seção"}

<!--en:05adf916-->
[Fio Condutor Pedagógico]{.kicker}

<!--en:a48d1fdf-->
- **Tensores e álgebra linear (lote `images`):** minilote do Fashion-MNIST `(256, 1, 28, 28)` achatado em $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ e multiplicado por $\mathbf{W} \in \mathbb{R}^{784 \times 10}$.

<!--en:e733e01c-->
- **Pré-processamento de dados (`house_tiny.csv`):** 10 casas com cômodos ausentes, tipos categóricos de telhado e diferenças de escala de $500\times$.

<!--en:ab706a3d-->
- **Cálculo e autograd (perda linear e fluxo de controle):** ajuste de $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ em 3 pontos e diferenciação através de laços em Python.

<!--en:3f8a21a9-->
- **Probabilidade (lançamentos de moeda e triagem):** bandas de confiança em $1/\sqrt{n}$ e diagnóstico médico bayesiano em dois estágios.

<!--en:caba10a0-->
::: {.slide title="Como Navegar pelos Preliminares e pelo Apêndice Matemático"}

<!--en:123f19cf-->
[Guia de Estudo]{.kicker}

<!--en:9b3735d4-->
- **Foco prático em sistemas:** cada conceito é combinado diretamente com código executável de framework sobre formas, tipos de dados, compartilhamento de memória e gradientes.

<!--en:094e4495-->
- **Seções indispensáveis:** mesmo que você já conheça NumPy e cálculo, estude **a seção de autograd** pela semântica do DAG (`detach`, riscos de mutação local) e **a seção de probabilidade** pelos erros padrão em amostras finitas.

<!--en:168f56e1-->
- **Demonstrações teóricas aprofundadas:** consulte os **Capítulos §{num:chap_mdl-linear-algebra}, §{num:chap_mdl-calculus} e §{num:chap_mdl-probability-statistics} (Apêndice Matemático)** para SVD, identidades de cálculo matricial e assintótica de MLE.

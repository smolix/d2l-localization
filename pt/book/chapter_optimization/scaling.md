<!--en:5a3beed9-->
# Escalonando Modelos

<!--en:408dded7-->
Redes neurais são desenvolvidas em pequena escala e implantadas em larga escala. Como um pré-treinamento com vários bilhões de parâmetros não comporta uma busca em grade sobre taxas de aprendizado, os profissionais ajustam hiperparâmetros em um pequeno **modelo proxy** da mesma família arquitetural e os transferem para a escala-alvo.

<!--en:4a3d2cb3-->
Sob a **parametrização padrão** (SP) usada por padrão nos frameworks de aprendizado profundo, em que os pesos das camadas são inicializados com variância $1/\text{fan-in}$ e todas as camadas compartilham uma única taxa de aprendizado global $\eta$, a taxa de aprendizado ótima *não se transfere entre larguras de modelo*. À medida que a largura $n$ da camada aumenta, um único passo do Adam altera as pré-ativações das camadas ocultas em $O(\eta n)$ porque os $n$ termos do produto matriz-vetor $\Delta\mathbf{W}\,\mathbf{h}$ alinham-se em sinal com as ativações de entrada $\mathbf{h}$. Consequentemente, a taxa de aprendizado ótima desloca-se para baixo conforme o modelo se alarga.

<!--en:c36434dd-->
A **Parametrização de Atualização Máxima** ($\mu\text{P}$, :citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`) elimina esse deslocamento escalonando a taxa de aprendizado e o multiplicador de saída de cada camada de acordo com o crescimento de seu fan-in e fan-out, garantindo que cada camada oculta experimente atualizações de atributos de ordem $\Theta(1)$ quando a largura $n \to \infty$. Nesta seção, medimos o deslocamento da taxa de aprendizado sob SP em uma faixa de $64\times$ de larguras de MLP ($n = 128$ a $8{,}192$), deduzimos a regra de escalonamento do primeiro passo, implementamos a $\mu\text{P}$ e a verificamos com a **verificação de coordenadas** de um passo :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024`, demonstramos a transferência zero-shot da taxa de aprendizado entre larguras e estendemos as regras para Transformers, otimizadores de norma espectral e profundidade.

<!--en:bcccc463-->
## Taxa de Aprendizado e Largura sob a Parametrização Padrão

<!--en:af4af4fc-->
### Uma Família de Larguras e o Deslocamento da Taxa de Aprendizado

<!--en:7589d0a5-->
Considere um MLP ReLU de três camadas ocultas no Fashion-MNIST cuja largura oculta $n$ varia em $\{128, 512, 2048, 8192\}$ (de $1.35 \times 10^5$ a $1.41 \times 10^8$ parâmetros). Observe como cada matriz de pesos escala com $n$:

<!--en:1835b8eb-->
* **Camada de entrada (`fc_in`, $784 \to n$):** o fan-in é fixo ($784$) e o fan-out cresce com $n$.

<!--en:f8c39e60-->
* **Camadas ocultas (`fc_h1`, `fc_h2`, $n \to n$):** tanto o fan-in quanto o fan-out crescem com $n$.

<!--en:3875366a-->
* **Leitura de saída (`fc_out`, $n \to 10$):** o fan-in cresce com $n$ e o fan-out é fixo ($10$).

<!--en:c63cee1e-->
Sob a parametrização padrão (SP), toda matriz de pesos é inicializada de $\mathcal{N}(0, 1/\text{fan-in})$, os vieses são inicializados em zero e todos os parâmetros compartilham uma única taxa de aprendizado $\eta$ do Adam. Primeiro achatamos e normalizamos as $60{,}000$ imagens de treinamento do Fashion-MNIST no acelerador:

<!--en:7e2c9b92-->
Em seguida, definimos `MLP(width)` com camadas $784 \to n \to n \to n \to 10$ inicializadas com desvio padrão $\text{fan-in}^{-1/2}$ e uma única taxa de aprendizado do Adam para todos os parâmetros:

<!--en:f6247999-->
Para medir como a taxa de aprendizado ótima varia com a largura $n$, `train_mlp` treina `arch(width)` por $400$ passos do Adam ($b = 512$) e retorna a perda média nos últimos $50$ passos (limitada em $2.5$ para execuções divergentes):

<!--en:e97b1233-->
Os auxiliares `sweep`, `print_optimum` e `plot_sweep` avaliam `train_mlp` em uma grade de larguras, taxas de aprendizado e sementes, ajustam a inclinação log–log da taxa de aprendizado ótima $\eta^\star(n)$ em função de $n$ e traçam as curvas de perda médias entre sementes:

<!--en:cf023828-->
Executamos agora `sweep` em `MLP` nas larguras $n \in \{128, 512, 2048, 8192\}$ e em $10$ taxas de aprendizado espaçadas logaritmicamente $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ com duas sementes compartilhadas:

<!--en:5b165635-->
Sob a parametrização padrão, as curvas de perda em forma de U deslocam-se continuamente para a esquerda à medida que a largura cresce: a taxa de aprendizado ótima cai de $16$ a $32\times$ (de $\sim 3.9 \times 10^{-3}$ na largura $128$ para $\sim 1$–$2 \times 10^{-4}$ na largura $8{,}192$, uma inclinação log–log de $-0.7$ a $-0.8$). Aplicar diretamente a taxa de aprendizado ótima da largura $128$ ao modelo de largura $8{,}192$ o empurra para o alto do braço direito instável de sua curva, anulando o benefício da contagem de parâmetros $1{,}000\times$ maior.

<!--en:73940d49-->
### Deslocamento da Taxa de Aprendizado Ótima no Primeiro Passo do Adam

<!--en:97b482bf-->
Para ver por que $\eta^\star$ precisa cair com a largura $n$, considere uma matriz quadrada de pesos ocultos $\mathbf{W} \in \mathbb{R}^{n \times n}$ que leva o vetor de ativações $\mathbf{h} \in \mathbb{R}^n$ em $\mathbf{z} = \mathbf{W}\mathbf{h}$. Como $W_{ij} \sim \mathcal{N}(0, 1/n)$ é independente de $\mathbf{h}$ na inicialização, cada coordenada $z_i$ tem variância $\Theta(1)$ independente de $n$.

<!--en:f9c50bae-->
Para um único exemplo com gradiente de saída retropropagado $\boldsymbol{\delta} = \partial \ell / \partial \mathbf{z}$, o gradiente dos pesos é o produto externo $\mathbf{G} = \boldsymbol{\delta}\mathbf{h}^\top$. No passo $1$, a atualização do Adam corrigida pelo viés é $\Delta\mathbf{W} = -\eta\,\operatorname{sign}(\mathbf{G}) = -\eta\,\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$. Avaliado no mesmo vetor de ativações $\mathbf{h}$, o deslocamento resultante na pré-ativação $z_i$ é

<!--en:9c11ca1e-->
em que $\overline{|h|} = \frac{1}{n}\sum_{j=1}^n |h_j| = \Theta(1)$. Como $\Delta W_{ij}$ é correlacionado com $h_j$, todos os $n$ termos da soma compartilham o mesmo sinal e somam-se de forma coerente ($O(n)$), em vez de se cancelarem como termos de inicialização com sinais aleatórios ($O(\sqrt{n})$). Para manter a atualização de atributos $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ invariante à largura $n$, a taxa de aprendizado de uma matriz oculta com fan-in $n$ deve escalar como **$\eta \propto 1/n$** (inclinação log–log $-1$; a inclinação empírica de $-0.7$ a $-0.8$ no MLP completo reflete um compromisso entre as matrizes ocultas $n \times n$ e a camada de entrada de fan-in fixo com seus vieses).

<!--en:4f96f93f-->
## Parametrização de Atualização Máxima ($\mu\text{P}$)

<!--en:566a00a4-->
### As Regras de Escalonamento da $\mu\text{P}$

<!--en:3045c227-->
Em vez de impor uma única taxa de aprendizado global a camadas com diferentes escalonamentos de fan-in, a **Parametrização de Atualização Máxima** ($\mu\text{P}$, :citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`) escala cada camada em relação a uma **largura base** de referência $n_{\text{base}}$ por meio do **multiplicador de largura** $m = n / n_{\text{base}}$ (:numref:`tab_mup-rules`):

<!--en:eeb982ac-->
1. **Pesos de entrada e vieses/normas 1D (fan-in fixo):** mantenha inalteradas a variância inicial $1/\text{fan-in}$ e a taxa de aprendizado $\eta$.

<!--en:e7f61de5-->
2. **Matrizes ocultas (fan-in e fan-out $\propto n$):** mantenha a variância inicial $1/\text{fan-in} = 1/n$ e escale a taxa de aprendizado do Adam como **$\eta / m$**, de modo que $(\eta / m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ em qualquer largura.

<!--en:7ed835f9-->
3. **Matriz de leitura de saída (fan-in $\propto n$, fan-out fixo):** como tanto $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ quanto $\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$ somam $n$ termos correlacionados nos logits de saída, $\mathbf{W}_{\text{out}}$ precisa ter elementos de magnitude $O(1/n)$ em vez de $O(1/\sqrt{n})$. Fixar a variância inicial não escalonada dos pesos em $1/n_{\text{base}}$, multiplicar os logits de saída por **$1/m$** na passagem direta e manter a taxa de aprendizado do Adam em $\eta$ garante que tanto os pesos efetivos de saída quanto suas atualizações escalem como $O(1/n)$, produzindo atualizações de logits de ordem $\Theta(1)$ em todas as larguras.

<!--en:d90f09c6-->
:Regras da Parametrização de Atualização Máxima ($\mu\text{P}$) para o Adam em relação à largura base $n_{\textrm{base}}$ com multiplicador de largura $m = n/n_{\textrm{base}}$.

<!--en:6387d4da-->
| Grupo de parâmetros | Variância inicial | Taxa de aprendizado do Adam | Multiplicador na passagem direta |

<!--en:7b26e829-->
| Pesos de entrada e todos os vieses | $1/\textrm{fan-in}$ (vieses $0$) | $\eta$ | $1$ |

<!--en:61e6392f-->
| Matrizes ocultas ($n \times n$) | $1/\textrm{fan-in} = 1/n$ | $\eta / m$ | $1$ |

<!--en:eb55f245-->
| Leitura de saída ($n \times d_{\text{out}}$) | $1/n_{\textrm{base}}$ | $\eta$ | $1/m$ |

<!--en:47f4466b-->
*(Definir `base_width=8192` torna `MuMLP` idêntico a `MLP` na maior largura $n = 8{,}192$, permitindo comparação direta com a varredura SP acima; em produção, `base_width` é definido como a largura do pequeno proxy e $m > 1$ escala até o modelo-alvo.)*

<!--en:f9ef91fe-->
### A Verificação de Coordenadas e a Transferência da Taxa de Aprendizado

<!--en:a1745e33-->
Para verificar uma implementação de $\mu\text{P}$ antes de lançar uma varredura, a **verificação de coordenadas** :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024` executa um único passo do Adam nas larguras $n \in \{128, 256, \ldots, 8192\}$ e mede a ativação absoluta média $\overline{|h_\ell|}$ de cada camada por meio de `activations` e `coord_check`:

<!--en:e4399e60-->
Executar `coord_check` no `MLP` sob parametrização padrão em sete larguras $n \in \{128, 256, \ldots, 8192\}$ com a taxa de aprendizado ótima da largura $128$ (`lr_128`) revela uma explosão severa das ativações com a largura:

<!--en:f73ce608-->
Executar exatamente o mesmo `coord_check` de um passo em `MuMLP` na taxa de aprendizado da largura base (`lr_base`) confirma que a $\mu\text{P}$ mantém invariantes entre larguras todas as três camadas ocultas e os logits de saída:

<!--en:c4ffb6a5-->
Sob SP (`MLP`), a camada $2$, a camada $3$ e os logits de saída aproximam-se de crescimentos $O(n)$, $O(n^2)$ e $O(n^3)$ nas maiores larguras (os logits sobem cerca de $1{,}000\times$ da largura $128$ para a largura $8{,}192$ após um único passo). Sob $\mu\text{P}$ (`MuMLP`), a escala das ativações de cada camada e dos logits permanece plana em todas as sete larguras.

<!--en:331675f0-->
Repetir a varredura de taxas de aprendizado de $400$ passos sob $\mu\text{P}$ confirma que a taxa de aprendizado ótima se alinha em toda a faixa de largura de $64\times$:

<!--en:31e73122-->
Por fim, comparamos a perda de treinamento obtida na largura $8{,}192$ ao transferir a taxa de aprendizado ajustada no proxy estreito de largura $128$ versus ajustá-la diretamente na largura $8{,}192$, tanto sob SP quanto sob $\mu\text{P}$:

<!--en:27fd3c74-->
Sob $\mu\text{P}$, a inclinação log–log de $\eta^\star(n)$ cai de $-0.7$ ou mais íngreme sob SP para próximo de zero (o ótimo se move em no máximo um passo de grade ao longo da faixa de largura de $64\times$): transferir a taxa de aprendizado ajustada na largura $128$ diretamente para a largura $8{,}192$ incorre em $\le 0.003$ nats de subotimalidade (bem abaixo do ruído de semente), em comparação com uma penalidade de $0.10\text{--}0.15$ nat sob SP.

<!--en:e827a369-->
## Extensões para Transformers e Otimizadores Espectrais

<!--en:69e119cb-->
### Regras da $\mu\text{P}$ para um Transformer

<!--en:268db817-->
Aplicar a $\mu\text{P}$ a um Transformer como o `TinyLM` (:numref:`subsec_tinylm`) com dimensão de modelo $d$ e multiplicador de largura $m = d / d_{\text{base}}$ segue exatamente a mesma classificação por fan-in/fan-out, com uma regra adicional para os logits de atenção (:numref:`tab_mup-transformer`): como os vetores aprendidos de consulta e chave se alinham durante o treinamento, seu produto escalar $\mathbf{q}^\top\mathbf{k}$ sobre a dimensão da cabeça $d_k \propto d$ cresce como $O(d_k)$, exigindo escalonamento da atenção por $1/d_k$ (um fator extra de $1/\sqrt{m}$ em relação ao escalonamento padrão $1/\sqrt{d_k}$ :cite:`Yang.Hu.Babuschkin.ea.2022`).

<!--en:dce81039-->
:Regras da Parametrização de Atualização Máxima ($\mu\text{P}$) para um Transformer sob o Adam ($m = d/d_{\textrm{base}}$).

<!--en:5544c29e-->
| Componente | Razão do escalonamento | Regra $\mu\text{P}$ |

<!--en:b2ca103d-->
| Embeddings, vieses 1D, escalas/deslocamentos de LayerNorm | Fan-in fixo (consulta em tabela ou elemento a elemento) | Taxa de aprendizado $\eta$ |

<!--en:b7eead8a-->
| Matrizes internas do bloco (`qkv`, `proj`, `mlp1`, `mlp2`) | Tanto o fan-in quanto o fan-out $\propto d$ | Taxa de aprendizado $\eta/m$, variância inicial $1/\text{fan-in}$ |

<!--en:bacec1e1-->
| Leitura de saída `head` | Fan-in $\propto d$, tamanho fixo de vocabulário $V$ | Variância inicial $1/d_{\text{base}}$, logits $\times 1/m$, taxa de aprendizado $\eta$ |

<!--en:9233479a-->
| Pontuações de produto escalar da atenção | Produto interno de vetores de dimensão $d_k$ alinhados | Escalar pontuações por $1/d_k$ (fator extra $1/\sqrt{m}$) |

<!--en:0594f77c-->
| Ramos residuais, quando a profundidade $L$ também cresce | $L$ saídas de ramos somam-se no fluxo residual | Multiplicar cada ramo por $L_{\text{base}}/L$ (:numref:`subsec_scaling-depth`) |

<!--en:4f055d08-->
### A Condição Espectral de Escalonamento e o Muon

<!--en:b6a05429-->
Como mostram :citet:`Yang.Simon.Bernstein.2023`, todas as regras da $\mu\text{P}$ podem ser unificadas sob um único princípio de norma de operador: para uma camada que leva $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ com $\|\mathbf{h}\|_2 = \Theta(\sqrt{d_{\text{in}}})$ em $\mathbf{z} \in \mathbb{R}^{d_{\text{out}}}$ com $\|\mathbf{z}\|_2 = \Theta(\sqrt{d_{\text{out}}})$, preservar ativações e atualizações de ordem $\Theta(1)$ por elemento exige que tanto a matriz de pesos $\mathbf{W}$ quanto sua atualização $\Delta\mathbf{W}$ tenham norma espectral

<!--en:fa248568-->
Para uma matriz oculta quadrada $n \times n$, a :eqref:`eq_spectral_condition` exige $\|\Delta\mathbf{W}\|_2 = \Theta(1)$. Sob o Adam, uma atualização de sinais de posto $1$ tem $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n)$, exigindo $\eta \propto 1/n$. Sob o Muon (:numref:`sec_muon`), a atualização ortogonalizada $\mathrm{NS}_5(\cdot)$ tem norma espectral unitária por construção; se for escalonada por $\sqrt{d_{\text{out}}/d_{\text{in}}}$ :cite:`Bernstein.2025`, sua taxa de aprendizado transfere-se diretamente entre larguras sem correção $1/m$ (ao passo que o fator $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$ ajustado ao AdamW da :numref:`sec_muon` tem norma espectral $\Theta(\eta\sqrt{n})$ e, portanto, escala como $\eta \propto 1/\sqrt{n}$; Exercício :exref:`ex_scaling-spectral`).

<!--en:868a1b58-->
### Profundidade, Decaimento de Pesos e Tamanho Finito

<!--en:9e0d2250-->
Até aqui variamos apenas a largura. Um aumento real de escala também adiciona camadas e, sob o AdamW, o decaimento de pesos precisa acompanhar o que quer que seja feito à taxa de aprendizado. Ambos exigem uma regra própria.

<!--en:dba6e1cd-->
Considere primeiro a profundidade. Em uma rede de $L$ blocos residuais, o fluxo residual é a soma das saídas de $L$ ramos. Se cada ramo contribui com $\Theta(1)$, a soma cresce com $L$, assim como o efeito de um passo do otimizador, já que todo bloco move a saída. O remédio tem a mesma forma do multiplicador de logits: multiplicar cada ramo residual por $(L_{\text{base}}/L)^{\alpha}$. Dois expoentes foram propostos. Com $\alpha = 1/2$, as saídas dos ramos somam-se como termos aleatórios independentes, o que de fato são na inicialização :cite:`Bordelon.Noci.Li.ea.2024,Yang.Yu.Zhu.ea.2024`. Com $\alpha = 1$, elas somam-se como termos alinhados, o que passam a ser depois que o treinamento os correlaciona. Esse é o mesmo argumento que deu $1/n$, e não $1/\sqrt{n}$, à camada de leitura. :citet:`Dey.Zhang.Noci.ea.2025` constatam que, em Transformers, apenas $\alpha = 1$ mantém todos os blocos aprendendo atributos à medida que $L$ cresce, e que a taxa de aprendizado então se transfere entre profundidades tal como se transfere entre larguras.

<!--en:b1564ca7-->
Em seguida vem o decaimento de pesos. Sob o AdamW, a escala de tempo de decaimento $\tau = 1/(\eta\lambda)$ define a rapidez com que os pesos se aproximam de sua norma de equilíbrio (:numref:`sec_adam`). Uma regra que divide a taxa de aprendizado de uma camada por $m$ e mantém $\lambda$ fixo faz o $\tau$ dessa camada crescer $m$ vezes, de modo que o modelo largo é regularizado de forma diferente do modelo pequeno no qual foi ajustado. Uma escolha consistente consiste em manter $\tau$ fixo: multiplicar $\lambda$ por $m$ sempre que $\eta$ for dividido por $m$ :cite:`Wang.Aitchison.2025`.

<!--en:05fb4210-->
Por fim, todas essas regras são exatas apenas no limite de tamanho infinito. Em larguras práticas, o ótimo ainda se desloca um pouco; em nossa própria varredura, ele se moveu por um passo da grade. Uma taxa de aprendizado transferida é, portanto, mais bem empregada como o centro de uma varredura estreita no tamanho-alvo, e não como substituto dela.

<!--en:30ac03ff-->
## Resumo

<!--en:21fa2891-->
Sob a parametrização padrão (SP), um único passo do Adam altera a saída de uma camada oculta com fan-in $n$ em $\Theta(\eta n)$, fazendo a taxa de aprendizado ótima $\eta^\star(n)$ deslocar-se para baixo conforme a rede se alarga. A **Parametrização de Atualização Máxima ($\mu\text{P}$)** escala as taxas de aprendizado das matrizes ocultas por $1/m$ (em que $m = n/n_{\text{base}}$), fixa a variância de inicialização da camada de saída em $1/n_{\text{base}}$ enquanto escala os logits por $1/m$, e escala as pontuações de atenção de Transformers por $1/d_k$, alcançando atualizações de atributos de ordem $\Theta(1)$ e transferência zero-shot da taxa de aprendizado entre larguras. Uma **verificação de coordenadas** de um passo confirma, ao longo de uma progressão geométrica de larguras, que as magnitudes das ativações das camadas permanecem planas após um passo do otimizador. Estender a transferência de hiperparâmetros para escalonamentos completos também multiplica os ramos residuais por $L_{\text{base}}/L$ com a profundidade e mantém constante a escala de tempo de decaimento $\tau = 1/(\eta\lambda)$ do AdamW à medida que as taxas de aprendizado por camada variam, fornecendo uma âncora assintótica em torno da qual varreduras estreitas na escala-alvo podem ser centradas.

<!--en:2294243a-->
## Exercícios

<!--en:eb385a8a-->
1. [code] **Diagnosticando regras defeituosas de $\mu\text{P}$ com a verificação de coordenadas.** Defina `base_width=128` em `MuMLP` e use `coord_check` em `lr_128` para testar três defeitos deliberados, um de cada vez: (a) omitir o multiplicador $1/m$ dos logits, (b) omitir o escalonamento $\eta/m$ da taxa de aprendizado oculta e (c) escalar a taxa de aprendizado oculta por $\eta/m^2$. Identifique quais erros `coord_check` captura imediatamente e por que encolher demais as atualizações ($\eta/m^2$) exige uma varredura de perda com múltiplos passos para ser detectado.
   :exlabel:`ex_scaling-breaking-mup`

<!--en:2edbcc08-->
1. [code] **Efeito da largura base de referência.** Execute novamente a varredura de $\mu\text{P}$ com `base_width=128` nas larguras $\{128, 512, 2048, 8192\}$, verifique que a inclinação log–log de $\eta^\star(n)$ permanece próxima de zero e identifique qual razão constante (razão entre as taxas de aprendizado da entrada e das camadas ocultas vs. escala inicial dos logits) explica a diferença de perda na largura $8{,}192$.
   :exlabel:`ex_scaling-base`

<!--en:539b6328-->
1. **Condição de norma espectral entre camadas e otimizadores.** ● Usando a :eqref:`eq_spectral_condition`, verifique que as regras da $\mu\text{P}$ da :numref:`tab_mup-rules` produzem atualizações nas camadas de entrada, ocultas e de saída com norma espectral $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ sob um passo do Adam de posto $1$, e deduza o escalonamento com a largura de $\eta$ necessário para o Muon (:numref:`sec_muon`) nas quatro matrizes de bloco do `TinyLM`.
   :exlabel:`ex_scaling-spectral`

<!--en:8547f990-->
1. [code] **Implementando a $\mu\text{P}$ e a verificação de coordenadas no `TinyLM`.** ● Aplique a :numref:`tab_mup-transformer` a `d2l.TinyLM` em `d_model` $\in \{64, 128, 256, 512, 1024\}$ (`num_heads=2`, `base_width=64`) e verifique, com uma verificação de coordenadas de um passo em $\eta = 3 \times 10^{-3}$, que todas as magnitudes de saída das subcamadas e dos logits permanecem planas com a largura.
   :exlabel:`ex_scaling-tinylm`

<!--en:599e7d9e-->
[Discussões](https://d2l.discourse.group/t/36766)

<!--en:0d4ec1de-->
Parametrização por Largura e Escalonamento μP<br>**deslocamento na parametrização padrão · primeiro passo coerente do Adam · Parametrização de Atualização Máxima (μP) · verificação de coordenadas · escalonamento espectral**

<!--en:a9b4c0e7-->
::: {.slide title="Por Que Taxas de Aprendizado de Proxies Falham ao Alargar Redes"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:0ec76e5d-->
- **Deslocamento na parametrização padrão (SP):** ajustar o Adam em um proxy estreito ($n = 128$, $\eta^\star \approx 3.9 \times 10^{-3}$) e transferi-lo para uma rede $64\times$ mais larga ($n = 8{,}192$) anula todo o aumento de $1{,}000\times$ em parâmetros (perda de $\approx 0.34$ vs. $\approx 0.23$ reajustada), pois $\eta^\star$ caiu $16\times$.

<!--en:cb5655ed-->
- **Parametrização de Atualização Máxima ($\mu\text{P}$, Yang et al., 2022):** escala as taxas de aprendizado por camada e os multiplicadores de leitura por $m = n/n_{\text{base}}$ para que $\eta^\star$ seja transferida zero-shot entre larguras.

<!--en:a92db96d-->
::: {.slide title="Crescimento de Fan-In e Fan-Out ao Longo das Larguras da Rede"}

<!--en:66082fdf-->
[Taxonomia das Camadas]{.kicker}

<!--en:5fa92e00-->
Em nosso MLP ReLU de 3 camadas ocultas $784 \to n \to n \to n \to 10$ para $n \in \{128, 512, 2048, 8192\}$, as quatro camadas lineares pertencem a três classes distintas de escalonamento:

<!--en:06963a03-->
- **1. Camada de entrada (`fc_in`, $784 \to n$):** o fan-in é fixo ($784$); apenas o fan-out cresce com $n$.

<!--en:c0cdd7e7-->
- **2. Camadas ocultas (`fc_h1`, `fc_h2`, $n \to n$):** **tanto o fan-in quanto o fan-out crescem com $n$**.

<!--en:ca2b2b6e-->
- **3. Leitura de saída (`fc_out`, $n \to 10$):** **o fan-in cresce com $n$**; o fan-out é fixo ($10$).

<!--en:9e3df0b0-->
- **Parametrização padrão (SP):** inicializa toda matriz de pesos de $\mathcal{N}(0, 1/\text{fan-in})$, vieses em $0$, e atribui uma única taxa de aprendizado global $\eta$ do Adam a todas as camadas.

<!--en:98d8af54-->
::: {.slide title="Sob SP, a Taxa de Aprendizado Ótima Cai 16–32×"}

<!--en:fac34e8c-->
[Medindo o Deslocamento sob SP]{.kicker}

<!--en:efdd57f4-->
- Varrendo o Adam em $10$ taxas de aprendizado espaçadas logaritmicamente $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ por $400$ passos ($b = 512$, $2$ sementes) nas larguras $n \in \{128, 512, 2048, 8192\}$:
  - À medida que a largura $n$ aumenta $64\times$ ($128 \to 8{,}192$), as curvas de perda em forma de U deslocam-se continuamente para a esquerda.
  - A taxa de aprendizado ótima cai **$16\text{--}32\times$** com inclinação log–log de **$-0.7$ a $-0.8$**.
  - Na largura $8{,}192$, o ótimo da largura $128$ fica no alto da parede direita instável da curva.

<!--en:78770f42-->
::: {.slide title="Por Que a Inicialização É Θ(1) Enquanto o Passo 1 do Adam É Θ(ηn)"}

<!--en:dee534f1-->
[Somas Coerentes vs. Incoerentes]{.kicker}

<!--en:405a434c-->
- **Na inicialização (sinais aleatórios incoerentes $\to \Theta(1)$):** $W_{ij} \sim \mathcal{N}(0, 1/n)$ é independente de $h_j = \Theta(1)$, logo $z_i = \sum_{j=1}^n W_{ij}h_j$ soma em quadratura até $\operatorname{Var}(z_i) = \Theta(1)$.

<!--en:668c78db-->
- **Após 1 passo do Adam (sinais alinhados $\to \Theta(\eta n)$):** $\Delta\mathbf{W} = -\eta\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$ alinha todos os sinais com $\mathbf{h}$:
  $$(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\,\operatorname{sign}(\delta_i)\sum_{j=1}^n |h_j| = -\eta\,\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$$

<!--en:abc1acbb-->
::: {.slide title="A Lei do Fan-In: Um Passo do Adam Desloca as Saídas em Θ(ηn)"}

<!--en:f63f6636-->
[Decomposição Quantitativa do Escalonamento]{.kicker}

<!--en:c9a3266a-->
Como todos os $n$ termos $|h_j| > 0$ somam-se com o mesmo sinal, um único passo do Adam altera a pré-ativação de uma unidade oculta em $\Theta(\eta n)$ em relação à sua escala inicial $\Theta(1)$:

<!--en:d1d6637e-->
| Largura oculta $n$ | Fan-in de `fc_h1`, `fc_h2`, `fc_out` | Deslocamento no passo 1 $\eta n$ em $\eta = 2^{-8} \approx 0.0039$ | Regime com $\eta = 0.0039$ fixo |

<!--en:6babbe25-->
| **$n = 128$** | $128$ | $0.50\times$ a escala de ativação | Refinamento estável de atributos |

<!--en:7dde032b-->
| **$n = 512$** | $512$ | $2.00\times$ a escala de ativação | Passo moderadamente grande |

<!--en:7433560c-->
| **$n = 2{,}048$** | $2{,}048$ | $8.00\times$ a escala de ativação | Ultrapassa a representação inicial |

<!--en:652c441d-->
| **$n = 8{,}192$** | $8{,}192$ | **$32.0\times$ a escala de ativação** | **Explosão catastrófica da camada** |

<!--en:c70c90f7-->
**Por que as taxas de aprendizado ocultas devem escalar como $1/n$:** manter $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ invariante entre larguras exige escalar a taxa de aprendizado do Adam de toda matriz oculta com fan-in $n$ como **$\eta_{\text{hidden}} \propto 1/n$** (inclinação log–log $-1$).

<!--en:8fd9dce5-->
::: {.slide title="Regras da Parametrização de Atualização Máxima (μP) para o Adam"}

<!--en:9d201f65-->
[Três Regras por Camada]{.kicker}

<!--en:07670065-->
- Em relação à largura base $n_{\text{base}}$ com multiplicador de largura $m = n / n_{\text{base}}$, a $\mu\text{P}$ (Yang et al., 2022) mantém as ativações e atualizações de cada camada em $\Theta(1)$ quando $m \to \infty$:
  - **1. Pesos de entrada e vieses 1D:** variância inicial $1/\text{fan-in}$, taxa de aprendizado do Adam $\eta$.
  - **2. Matrizes ocultas ($n \times n$):** variância inicial $1/n$, taxa de aprendizado do Adam escalonada **$\eta / m$**.
  - **3. Leitura de saída ($n \to d_{\text{out}}$):** variância inicial **$1/n_{\text{base}}$**, LR do Adam $\eta$, multiplicador na passagem direta **$1/m$**.

<!--en:d8939ca9-->
::: {.slide title="Por Que a Camada de Saída Deve Tirar a Média (1/n) e a Largura Base"}

<!--en:4d5ce1ee-->
[Escalonamento de Saída e Âncora de Referência]{.kicker}

<!--en:536ba6fc-->
- **1. Atualização dos pesos de leitura $\frac{1}{m}\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$:** soma $n$ termos alinhados em sinal; dividir os logits por $m = n/n_{\text{base}}$ mantém a atualização dos logits em $\Theta(1)$ com taxa de aprendizado $\eta$.

<!--en:1dcaade6-->
- **2. Atualização dos atributos de entrada $\frac{1}{m}\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$:** $\Delta\mathbf{h}$ alinhado soma $n$ termos de tamanho $|\frac{1}{m}W_{\text{out},ij}|$; manter a variância inicial não escalonada em $1/n_{\text{base}}$ torna os pesos efetivos $O(1/n)$ para que a soma permaneça $\Theta(1)$.

<!--en:48fe6108-->
- **Largura base $n_{\text{base}}$:** em $n = n_{\text{base}}$ ($m = 1$), a $\mu\text{P}$ coincide identicamente com a SP.

<!--en:b975586f-->
::: {.slide title="Implementando μP em 15 Linhas de Código"}

<!--en:7387d4d7-->
[Criando Subclasse da Parametrização Padrão]{.kicker}

<!--en:33500d1b-->
- Definir `base_width=8192` ($m = 1$ em $n = 8{,}192$) torna `MuMLP` idêntico a `MLP` na rede mais larga, de modo que ambas as varreduras compartilham exatamente a mesma âncora em $n = 8{,}192$:
  - **Regra 3 (`__init__`):** multiplique os pesos de `fc_out` (inicializados com desvio padrão $1/\sqrt{n}$) por $\sqrt{m} = \sqrt{n / n_{\text{base}}}$ para que a variância passe a ser $\frac{1}{n} \cdot \frac{n}{n_{\text{base}}} = \frac{1}{n_{\text{base}}}$.
  - **Regra 3 (`forward`):** divida por $m$ os atributos que entram em `fc_out`.
  - **Regra 2 (`configure_adam`):** defina a taxa de aprendizado das matrizes ocultas como `lr / self.m`.

<!--en:0cab36e2-->
::: {.slide title="Verificação de Coordenadas em Um Passo: SP Explode como O(n³)"}

<!--en:52ccdc68-->
[Verificando o Escalonamento Antes do Treinamento]{.kicker}

<!--en:18cd5ae7-->
- A **verificação de coordenadas** (Yang et al., 2022) executa **1 passo do Adam** em um único minilote nas larguras $n \in \{128, 256, \ldots, 8192\}$ e traça a ativação absoluta média $\overline{|h_\ell|}$ de cada camada.

<!--en:d06cb3c5-->
- **Sob a parametrização padrão (`MLP`):**
  - **Camada 1 (`fc_in`, fan-in $784$):** plana em todas as larguras ($\Theta(1)$).
  - **Camada 2 (`fc_h1`, fan-in $n$):** cresce linearmente com a largura como **$O(n)$** (inclinação $+1$).
  - **Camada 3 (`fc_h2`):** compõe a explosão da entrada da Camada 2 com sua própria atualização $O(n)$, crescendo como **$O(n^2)$** (inclinação $+2$).
  - **Logits de saída (`fc_out`):** sobem cerca de $1{,}000\times$ ao longo da faixa de larguras, aproximando-se de **$O(n^3)$** (inclinação $+3$) nas maiores larguras.

<!--en:9bd53b1e-->
::: {.slide title="Sob μP, a Verificação de Coordenadas de Toda Camada É Plana"}

<!--en:286aad5d-->
[Atualizações de Atributos Invariantes à Largura]{.kicker}

<!--en:9e229c1a-->
- Executar exatamente a mesma verificação de coordenadas de 1 passo em `MuMLP` para $n \in \{128, 256, \ldots, 8192\}$ produz **quatro curvas completamente planas** ($\Theta(1)$ em todas as camadas e larguras).

<!--en:f71d1e81-->
- **Assimetria diagnóstica importante:**
  - Curvas ascendentes em uma verificação de coordenadas **condenam** de imediato uma implementação defeituosa de $\mu\text{P}$ (por exemplo, esquecer a escala $1/m$ nos logits ou a taxa de aprendizado oculta $\eta/m$).
  - Curvas planas descartam atualizações *explosivas* ($\gg \Theta(1)$), mas uma taxa de aprendizado excessivamente encolhida (como $\eta/m^2$) também parece plana após 1 passo porque os pesos mal se movem em relação à inicialização.

<!--en:3ebfccd2-->
::: {.slide title="Transferência Zero-Shot da Taxa de Aprendizado entre Larguras sob μP"}

<!--en:bafccee3-->
[Ótimos Alinhados em uma Faixa de Largura de 64×]{.kicker}

<!--en:64f9204f-->
- Repetindo a varredura de taxas de aprendizado de $400$ passos em $n \in \{128, 512, 2048, 8192\}$ sob $\mu\text{P}$:
  - As curvas em forma de U agora **alinham-se verticalmente** por toda a faixa de largura de $64\times$ (135K a 141M de parâmetros).
  - A inclinação log–log de $\eta^\star(n)$ cai de cerca de $-0.7$ sob SP para **perto de zero**, no máximo cerca de $0.2$ (o ótimo permanece em $2.4 \times 10^{-4}$ ou a um passo de grade em todas as larguras).
  - Redes mais largas atingem perda de treinamento estritamente menor exatamente na mesma taxa de aprendizado compartilhada.

<!--en:857d3391-->
::: {.slide title="Quantificando a Penalidade de Transferência: SP vs. μP"}

<!--en:a5e071c9-->
[Custo da Transferência do Proxy ao Alvo]{.kicker}

<!--en:0ac8c2e6-->
- Quanta perda pagamos na largura $8{,}192$ ao usar a taxa de aprendizado ajustada no proxy estreito de largura $128$ ($1{,}000\times$ menor) em vez de reajustar na largura $8{,}192$?
  - **Sob SP:** perde **$0.09\text{--}0.15$ nats** ($\approx 0.34$ vs. $\approx 0.23$), sem superar nem o próprio proxy estreito de largura $128$.
  - **Sob $\mu\text{P}$:** perde **$\le 0.003$ nats** ($\approx 0.23$ em ambos os casos), completamente indistinguível do ruído de semente.

<!--en:5a39ad1e-->
- Observe também que, sob $\mu\text{P}$, redes proxy mais estreitas sobem mais cedo à direita de $\eta^\star$ (em que o tamanho do passo $\eta/m$ atinge o tamanho inicial dos pesos $1/\sqrt{n}$ em $\eta = \sqrt{n}/n_{\text{base}}$), de modo que uma taxa estável no proxy estreito tem estabilidade garantida no modelo-alvo largo.

<!--en:73610737-->
::: {.slide title="Estendendo μP a Transformers: A Regra 1/d_k na Atenção"}

<!--en:0ad718a6-->
[Parametrização em Transformers]{.kicker}

<!--en:b0391a2b-->
- **Embeddings e normas/vieses 1D (fan-in $= 1$):** inicialização padrão, taxa de aprendizado completa $\eta$ do AdamW.

<!--en:3d100eed-->
- **Matrizes internas 2D (`qkv`, `proj`, `mlp`):** variância inicial $1/\text{fan-in}$, taxa de aprendizado escalonada do AdamW **$\eta / m$** ($m = d/d_{\text{base}}$).

<!--en:ad107758-->
- **Leitura `head` ($d \to V$):** variância inicial $1/d_{\text{base}}$, logits diretos **$\times 1/m$**, taxa de aprendizado $\eta$.

<!--en:182b8649-->
- **Pontuações de atenção ($\mathbf{q}^\top\mathbf{k}$ sobre $d_k \propto d$):** escale por **$1/d_k$** em vez de $1/\sqrt{d_k}$ porque atualizações alinhadas $\Delta\mathbf{q}, \Delta\mathbf{k}$ somam $d_k$ produtos coerentes ($\Theta(d_k)$).

<!--en:95cd604b-->
::: {.slide title="A Condição Espectral: ||ΔW||₂ = Θ(√(d_out/d_in))"}

<!--en:578f5191-->
[Unificação por Norma de Operador]{.kicker}

<!--en:7fa0410b-->
- **Condição espectral universal (Yang, Simon & Bernstein, 2023):** manter as ativações $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ e $\mathbf{z} = \mathbf{W}\mathbf{h} \in \mathbb{R}^{d_{\text{out}}}$ em $\Theta(1)$ por elemento exige:
  $$\|\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right), \quad \|\Delta\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right)$$

<!--en:f5699c24-->
- **O passo 1 do Adam é um produto externo de sinais de posto 1:** $\|\Delta\mathbf{W}\|_2 = \eta\|\mathbf{s}\|_2\|\mathbf{t}\|_2 = \Theta(\eta\sqrt{d_{\text{out}}d_{\text{in}}})$, o que coincide com $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ se e somente se **$\eta \propto 1/d_{\text{in}}$**.

<!--en:ee382d10-->
::: {.slide title="Escalonamento por Largura para Otimizadores Espectrais (Muon vs. AdamW)"}

<!--en:3afb9cbc-->
[Comparando Normas Espectrais de Atualização]{.kicker}

<!--en:7832438a-->
- Para uma matriz oculta $n \times n$, exigir $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{n/n}) = \Theta(1)$ determina como $\eta$ escala com a largura $n$:
  - **AdamW:** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n) \implies$ **$\eta \propto 1/n$** ($\eta/m$).
  - **Muon ($0.2\sqrt{n}\,\mathrm{NS}_5$):** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta\sqrt{n}) \implies$ **$\eta \propto 1/\sqrt{n}$** ($\eta/\sqrt{m}$).
  - **Muon com escala espectral ($\sqrt{d_{\text{out}}/d_{\text{in}}}\,\mathrm{NS}_5$):** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta) \implies$ **$\eta = \Theta(1)$** (transfere-se sem fator $1/m$).

<!--en:72d1c9ec-->
::: {.slide title="Teste de Conceitos: Somas Coerentes, Verificação de Coordenadas e μP"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:98667bb9-->
Teste seu domínio da parametrização por largura em três problemas concretos:

<!--en:c12733f2-->
1. **Dobrando a largura sob SP:** se você dobrar a largura oculta $n$ de nosso MLP com uma taxa de aprendizado $\eta$ fixa do Adam, por qual fator o primeiro passo do Adam altera a saída de (a) a matriz de entrada `fc_in` ($784 \to n$), (b) a matriz oculta `fc_h1` ($n \to n$) e (c) a matriz de leitura `fc_out` ($n \to 10$)?

<!--en:a870f9d8-->
2. **Lendo uma verificação de coordenadas defeituosa:** você implementa a $\mu\text{P}$ com $m = n/n_{\text{base}} \ge 1$, lembrando-se de definir a taxa de aprendizado das matrizes ocultas como $\eta/m$, mas esquecendo-se de dividir os logits de saída por $m$. Como ficarão as 4 curvas da verificação de coordenadas de 1 passo?

<!--en:557b98b6-->
**Respostas:**

<!--en:b57ef8f1-->
1. O passo 1 desloca a saída de uma camada em $\Theta(\eta \cdot \text{fan-in})$: (a) `fc_in` tem fan-in fixo $784$ $\to$ **$1\times$ (inalterado)**; (b) `fc_h1` e (c) `fc_out` têm ambos fan-in $n$ $\to$ **deslocamento $2\times$ maior**.

<!--en:c317d270-->
2. As camadas 1, 2 e 3 (`h1`, `h2`, `h3`) ficarão **completamente planas ($\Theta(1)$)**, enquanto a **curva dos logits de saída crescerá linearmente com a largura como $O(n)$ (inclinação $+1$)** porque $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ soma $n$ termos alinhados sem o divisor $1/m$.

<!--en:aed1d2bd-->
::: {.slide title="Teste de Conceitos: Escalonando Taxas de Aprendizado Ocultas com a Largura"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:11fd7a6d-->
3. **Reduzindo taxas de aprendizado de $n = 128$ para $n = 2{,}048$ ($m = 16$):** por qual fator a taxa de aprendizado das matrizes ocultas deve ser dividida ao alargar $16\times$ sob (a) o Adam com $\mu\text{P}$, (b) o Muon com o fator $0.2\sqrt{\max(m,n)}$ e (c) o Muon com o fator $\sqrt{d_{\text{out}}/d_{\text{in}}}$?

<!--en:23db34b8-->
**Resposta:**

<!--en:67a49071-->
3. Para um alargamento de $16\times$ ($m = 16$): (a) o Adam em $\mu\text{P}$ divide por **$m = 16\times$**; (b) o Muon escalonado pelo AdamW divide por **$\sqrt{m} = 4\times$**; (c) o Muon escalonado por norma de operador divide por **$1\times$ (sem alteração)**.

<!--en:74d2891e-->
::: {.slide title="Resumo: Parametrização por Largura e Escalonamento μP"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:eaf9cd77-->
| Conceito / regra | Mecanismo matemático | Comportamento de escala vs. largura $n$ ($m = n/n_{\text{base}}$) | Papel prático em engenharia |

<!--en:5f7b6c9b-->
| **Deslocamento de passo 1 sob SP** | $(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$ | A soma coerente de $n$ sinais alinhados cresce como $\Theta(\eta n)$ | Faz $\eta^\star(n)$ cair $16\text{--}32\times$ de $n=128 \to 8{,}192$ |

<!--en:8e8b183f-->
| **Regra $\mu\text{P}$ para camada oculta** | Variância inicial $1/n$, taxa do Adam $\eta / m$ | $(\eta/m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ | Cancela a soma $O(n)$ de fan-in em matrizes internas $n \times n$ |

<!--en:91432ff5-->
| **Regra $\mu\text{P}$ para camada de saída** | Variância inicial $1/n_{\text{base}}$, logits $\times 1/m$, taxa $\eta$ | Pesos efetivos e atualizações escalam como $O(1/n)$ | Mantém $\Delta\mathbf{W}_{\text{out}}\mathbf{h}$ e $\mathbf{W}_{\text{out}}\Delta\mathbf{h}$ em $\Theta(1)$ |

<!--en:e70900c8-->
| **Verificação de coordenadas de 1 passo** | Traçar $\overline{|h_\ell|}$ vs. $n \in \{128, \ldots, 8192\}$ após 1 passo | SP explode como $O(n), O(n^2), O(n^3)$; $\mu\text{P}$ fica plana | Detecta multiplicadores $\mu\text{P}$ ausentes em segundos antes de treinar |

<!--en:40a09169-->
| **Condição espectral** | $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ | Unifica o Adam ($\eta \propto 1/n$) e o Muon ($\eta \propto 1/\sqrt{n}$ ou $1$) | Viabiliza transferência zero-shot de hiperparâmetros a partir de proxies pequenos |

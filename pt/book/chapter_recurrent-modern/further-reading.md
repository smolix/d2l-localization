<!--en:7902ddfd-->
# Leitura Complementar

<!--en:73a3f808-->
Ao longo deste capítulo, você construiu as camadas recorrentes que modelos modernos de contexto longo combinam com atenção, traçou suas raízes até a LSTM e mediu onde um estado de tamanho fixo esgota sua capacidade. A maior parte dessa literatura tem menos de cinco anos, e nem tudo perdurará. Esta seção examina as extensões e questões em aberto que o capítulo deixou de fora, juntamente com implementações de referência e tutoriais.

<!--en:612fedb7-->
## Recorrência e Atenção Juntas

<!--en:1ef2b51a-->
### Modelos Híbridos na Prática

<!--en:aa35300a-->
A :numref:`sec_hybrids` perguntou em seus exercícios quanta atenção um híbrido precisa e em que posição da pilha ela deve ficar; uma terceira questão é se a atenção por janela deslizante pode substituir a atenção global. A comparação pareada de 8B de parâmetros de :citet:`Waleffe.Byeon.Riach.ea.2024` mistura 24 camadas Mamba-2 com 4 camadas de atenção (cerca de 8% de todas as camadas incluindo MLPs), posiciona uma camada Mamba-2 primeiro para que nenhum embedding posicional seja necessário e espaça as camadas de atenção uniformemente. Nessa proporção, o híbrido igualou ou superou um Transformer em todos os doze benchmarks padrão, enquanto modelos Mamba puros ficaram atrás no MMLU de cinco exemplos e na consulta de lista telefônica.

<!--en:4989e43e-->
Modelos em produção variam em sua proporção exata: Qwen3-Next :cite:`Qwen.Team.2025` e Kimi Linear :cite:`Kimi.Team.2025b` usam uma camada de atenção em quatro em torno de recorrências baseadas na regra delta (:numref:`sec_deltanet`), Jamba :cite:`Lieber.Lenz.Bata.ea.2024,Jamba.Team.2024` usa uma em oito, e Nemotron-H :cite:`NVIDIA.2025` mantém camadas Mamba-2. O Griffin :cite:`De.Smith.Fernando.ea.2024` descarta completamente a atenção global, intercalando duas camadas de recorrência diagonal com portas com uma camada de atenção por janela deslizante (:numref:`sec_windowed-linear-attention`); como uma janela retém apenas seus últimos $w$ tokens, a consulta exata se degrada assim que o contexto excede a largura da janela.

<!--en:7c7b05c9-->
### Destilação a Partir de Transformers

<!--en:0d2fecc1-->
Em vez de pré-treinar um modelo recorrente ou híbrido do zero, pode-se converter um Transformer pré-treinado inicializando camadas de estado matricial a partir de suas projeções de atenção (:numref:`sec_matrix-state`) e aplicando destilação. :citet:`Wang.Paliotta.May.ea.2024` retêm um subconjunto de camadas de atenção para formar um híbrido, enquanto :citet:`Bick.Li.Xing.ea.2024` alinham progressivamente mapas de atenção, estados ocultos e saídas finais usando 3B–5B de tokens — menos de 1% do orçamento original de pré-treinamento.

<!--en:c931a33c-->
### Entre um Estado Fixo e um Cache Completo

<!--en:b73440ae-->
Dois projetos interpolam entre um estado de tamanho fixo e um cache KV completo. O Based :cite:`Arora.Eyuboglu.Zhang.ea.2024` combina uma aproximação de Taylor de segunda ordem para $\exp(\mathbf{q}^\top\mathbf{k})$ com atenção exata por janela deslizante, trocando diretamente tamanho de estado por recuperação. A atenção log-linear :cite:`Guo.Yang.Goel.ea.2025` mantém um estado matricial por bloco diádico de histórico (dobrando de comprimento à medida que recua no passado), de modo que a memória cresce como $O(\log T)$ e se aplica diretamente ao Mamba-2 e ao Gated DeltaNet.

<!--en:7cbafdb7-->
## Escrevendo em uma Memória Matricial

<!--en:94200efd-->
### Expressividade de Modelos de Estado Fixo

<!--en:2546ce6c-->
Algumas tarefas sequenciais permanecem fora do alcance de recorrências lineares diagonais ou invariantes no tempo independentemente do tamanho do estado. Considere rastrear uma bola sob cinco copos ao longo de uma sequência de trocas — compondo permutações no grupo simétrico $S_5$. :citet:`Merrill.Petty.Sabharwal.2024` provam que modelos de espaço de estados com transições diagonais ou fixas (incluindo S4 e Mamba), assim como Transformers, calculam apenas funções na classe de circuitos de limiar de profundidade constante $\mathsf{TC}^0$. Compor permutações de cinco ou mais elementos é um problema completo para $\mathsf{NC}^1$ (circuitos de profundidade logarítmica) e, portanto, está fora de $\mathsf{TC}^0$, a menos que $\mathsf{TC}^0 = \mathsf{NC}^1$. (Com três ou quatro copos, o grupo simétrico é solúvel e permanece dentro de $\mathsf{TC}^0$.)

<!--en:f8e23517-->
Como a transição da regra delta $\mathbf{I} - \beta_t \mathbf{k}_t\mathbf{k}_t^\top$ é dependente da entrada e não diagonal, a barreira de $\mathsf{TC}^0$ não a descarta. Contudo, :citet:`Grazzi.Siems.Franke.ea.2025` mostram que, em precisão finita, qualquer recorrência linear cujos autovalores de transição estejam estritamente em $[0, 1]$ não consegue calcular paridade e, portanto, não consegue rastrear trocas em comprimentos arbitrários. O `GatedDeltaNet` padrão usa $\beta_t \in (0, 1)$ vindo de uma sigmoide e recai nessa restrição. Permitir $\beta_t \in (0, 2)$ deixa a transição atingir autovalores negativos: em $\beta_t = 2$ com chave $(\mathbf{e}_i - \mathbf{e}_j)/\sqrt{2}$, $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ é uma reflexão que troca as coordenadas $i$ e $j$. A :numref:`subsec_dn-state-tracking` treina essa variante na paridade.

<!--en:3f6b1545-->
### Regras Delta Generalizadas, Portas Exponenciais e Memórias em Rede

<!--en:c04474bb-->
- **Regras delta generalizadas.** O RWKV-7 :cite:`Peng.Zhang.Goldstein.ea.2025` desacopla a projeção de posto um da regra delta ao decair cada coordenada à sua própria taxa, apagar ao longo de um vetor de chave e escrever ao longo de um vetor de chave distinto, produzindo uma transição assimétrica capaz de reconhecer qualquer linguagem regular. O DeltaProduct :cite:`Siems.Carstensen.Zela.ea.2025` compõe múltiplas reflexões $\prod_i (\mathbf{I} - \beta_i\mathbf{k}_i\mathbf{k}_i^\top)$ por token para que um único passo possa representar permutações de posto mais alto.

<!--en:bb0b5dc5-->
- **Portas exponenciais.** Uma porta de entrada sigmoide limita o peso de escrita de qualquer token individual a $1$. A mLSTM do xLSTM :cite:`Beck.Poppel.Spanring.ea.2024,Beck.Poppel.Lippe.ea.2025` usa portas de entrada exponenciais combinadas com um estado normalizador acumulado e a estabilização log-max online da :numref:`sec_attention-at-scale`.

<!--en:2ccd6ad0-->
- **Memórias em rede.** O TTT :cite:`Sun.Li.Dalal.ea.2024` e o Titans :cite:`Behrouz.Zhong.Mirrokni.2025` generalizam a visão de gradiente online da :numref:`sec_deltanet` ao substituir a matriz $\mathbf{S}_t$ por uma camada linear ou um pequeno MLP atualizado por passos de gradiente por token (com momento e decaimento de pesos no Titans). Se pesos rápidos não lineares recuperam mais associações por byte de estado do que uma matriz com igual número de parâmetros permanece uma questão em aberto.

<!--en:4a2e0640-->
## Modelos de Espaço de Estados e Convoluções Longas

<!--en:39f0ce63-->
### Memória por Projeção Polinomial

<!--en:7f7109f7-->
A :numref:`sec_ssm` inicializou as taxas do S4D como $\lambda_n = -n$. Essa escolha tem origem no HiPPO :cite:`Gu.Dao.Ermon.ea.2020`, que mantém os coeficientes da melhor aproximação por polinômios ortogonais de grau $(N-1)$ para o histórico de entrada $x(s)$ ($s \le t$). Esses coeficientes satisfazem uma EDO linear com uma matriz HiPPO triangular inferior fixa $\mathbf{A}$. O S4 :cite:`Gu.Goel.Re.2022` tornou o sistema invariante no tempo (correspondendo a polinômios de Legendre sobre um histórico deformado exponencialmente :cite:`Gu.Johnson.Timalsina.ea.2023`) e decompôs $\mathbf{A}$ em uma matriz normal mais uma correção de posto baixo para avaliação rápida do kernel. O S4D :cite:`Gu.Gupta.Goel.Re.2022` mostrou que manter apenas os elementos diagonais (autovalores complexos ou a diagonal real $-1, \ldots, -N$) recupera quase o mesmo desempenho com uma fração do maquinário. O S5 :cite:`Smith.Warrington.Linderman.2023` substituiu os SSMs escalares por canal por um único SSM diagonal de múltiplas entradas e múltiplas saídas avaliado via varredura paralela (:numref:`subsec_parallel-scans`), e a tese de Gu :cite:`Gu.2023` sintetiza essa linha de trabalho.

<!--en:b85a1f39-->
### Sucessores do Mamba, Recorrências Lineares Diretas e Convoluções Longas

<!--en:663c5fb6-->
- **Mamba-2 e Mamba-3.** O Mamba-2 :cite:`Dao.Gu.2024` compartilha um decaimento escalar em cada cabeça para formular o treinamento na forma em blocos por multiplicação de matrizes da :numref:`sec_matrix-state`. O Mamba-3 :cite:`Lahoti.Li.Chen.ea.2026` introduz discretização trapezoidal, estados complexos para rastreamento rotacional e atualizações de múltiplas entradas que elevam a intensidade aritmética durante a decodificação autorregressiva.

<!--en:41f26e23-->
- **Unidade Recorrente Linear (LRU).** :citet:`Orvieto.Smith.Gu.ea.2023` parametrizam diretamente uma recorrência diagonal discreta com autovalores complexos dentro do disco unitário e uma normalização de entrada $\sqrt{1 - |\lambda|^2}$, igualando SSMs em tempo contínuo no Long Range Arena e motivando a RG-LRU de valores reais usada no Griffin.

<!--en:f884f3ad-->
- **Convoluções longas.** O H3 :cite:`Fu.Dao.Saab.ea.2023` encadeou um SSM de deslocamento com um SSM associativo multiplicativo, e o Hyena :cite:`Poli.Massaroli.Nguyen.ea.2023` substituiu inteiramente o kernel do SSM por um filtro de comprimento completo parametrizado implicitamente e avaliado em $O(T \log T)$ via a FFT. Como convoluções longas gerais carecem de um estado recorrente compacto para decodificação em $O(1)$, modelos de linguagem favoreceram amplamente SSMs recorrentes, enquanto convoluções longas permanecem populares em genômica.

<!--en:0a293908-->
## Além da Linguagem

<!--en:93ad1fb9-->
Fora da modelagem de linguagem, varreduras bidirecionais sobre patches de imagem impulsionam o Vision Mamba :cite:`Zhu.Liao.Zhang.ea.2024` e o VMamba :cite:`Liu.Tian.Zhao.ea.2024`; pilhas S4 multiescala modelam formas de onda de áudio bruto no SaShiMi :cite:`Goel.Gu.Donahue.ea.2022`; e contextos genômicos de milhões de nucleotídeos são modelados com convoluções longas no HyenaDNA :cite:`Nguyen.Poli.Faizi.ea.2023` ou com camadas Mamba bidirecionais equivariantes por complemento reverso no Caduceus :cite:`Schiff.Kao.Gokaslan.ea.2024`.

<!--en:30616fcb-->
## Implementações de Referência e Tutoriais

<!--en:471ed40c-->
- **Implementações:** [The Annotated S4](https://srush.github.io/annotated-s4/) (Rush & Karamcheti, 2022) constrói o S4 completo linha por linha; [state-spaces/mamba](https://github.com/state-spaces/mamba) (Gu & Dao) fornece a implementação de referência do Mamba e do `ssd_minimal` do Mamba-2, enquanto [mamba-minimal](https://github.com/johnma2006/mamba-minimal) apresenta um Mamba em PyTorch em arquivo único (:numref:`sec_mamba`); [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) disponibiliza kernels em Triton para GLA, DeltaNet e Gated DeltaNet (:numref:`sec_matrix-state` e :numref:`sec_deltanet`); [Gated DeltaNet for Linear Attention](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/08_deltanet) (Raschka, 2025) oferece um tutorial do zero sobre híbridos com Gated DeltaNet; e [zoology](https://github.com/HazyResearch/zoology) fornece a suíte sintética de recuperação associativa usada na :numref:`sec_matrix-state` e na :numref:`sec_hybrids`.

<!--en:46cc938d-->
- **Exposições e revisões:** [On the Tradeoffs of SSMs and Transformers](https://goombalab.github.io/blog/2025/tradeoffs/) e [State Space Duality (Mamba-2), parts I–IV](https://goombalab.github.io/blog/2024/mamba2-part1-model/) (Gu & Dao, 2024–2025); [A Visual Guide to Mamba and State Space Models](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state) (Grootendorst, 2024); [DeltaNet Explained, parts I–III](https://sustcsonglin.github.io/blog/2024/deltanet-1/) (Yang, 2024); e [Test-Time Regression](https://arxiv.org/abs/2501.12352) (Wang, Shi & Fox, 2025) para a visão unificada de memória como regressão ao final da :numref:`sec_deltanet`.

<!--en:3ed01eb7-->
[Discussões](https://d2l.discourse.group/t/36786)

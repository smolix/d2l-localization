<!--en:c4c997a5-->
# Receitas Modernas de Treinamento para Redes Convolucionais

<!--en:ab7bab8c-->
Ao longo deste capítulo, esforçamo-nos para manter constante o procedimento de treinamento dentro de cada seção, de modo que diferenças de acurácia pudessem ser atribuídas à arquitetura. Mesmo sob essas condições controladas, simplesmente alterar a taxa de aprendizado de pico deslocou a acurácia da VGG em 1.5 ponto percentual (:numref:`sec_blocks`). Benchmarks publicados costumam ser muito menos controlados: uma rede recém-proposta é treinada com os mais recentes truques de otimização e regularização e depois comparada a um baseline clássico cuja acurácia é copiada de um artigo escrito anos antes. Quanto de um avanço relatado decorre de fato da *receita de treinamento* (o otimizador, o escalonamento da taxa de aprendizado, o aumento de dados, a regularização e a duração do treinamento) em vez da própria arquitetura?

<!--en:ef4de680-->
A ResNet-50, irmã mais profunda da ResNet-18 que construímos na :numref:`sec_resnet`, fornece uma resposta impressionante. Sem alterar uma única camada da arquitetura de 2015, :citet:`wightman2021resnet` retreinou a ResNet-50 usando práticas de treinamento do início da década de 2020 e elevou sua acurácia top-1 no ImageNet de 76.1% para 80.4% — um salto de 4.3 pontos impulsionado puramente pela receita de treinamento. Esse ganho iguala ou supera as melhorias reivindicadas por muitas arquiteturas novas publicadas nos anos intermediários. Consequentemente, sempre que um artigo reivindica um ganho de dois pontos sobre um baseline treinado com uma receita desatualizada, não é possível saber se o mérito cabe à arquitetura ou à receita.

<!--en:a50801f9-->
Nesta seção, examinamos o que mudou entre 2015 e 2022, implementamos cada ingrediente central em poucas linhas de código e treinamos uma ResNet-18 idêntica sob uma receita clássica e sob uma receita moderna para observar diretamente a diferença. Nenhuma dessas técnicas está restrita a convoluções: exatamente o mesmo conjunto de ferramentas impulsiona o treinamento moderno de Transformers, tornando esta seção uma base geral para a prática moderna de aprendizado profundo.

<!--en:b7d3f81b-->
## Receitas de Treinamento de 2015 a 2022

<!--en:8981fbca-->
A receita original da ResNet de 2015 já era cuidadosamente ajustada: SGD com momento (:numref:`sec_efficient_cnns`), decaimento de pesos, decaimento em degraus da taxa de aprendizado (dividindo por 10 duas vezes) e recortes aleatórios com espelhamentos horizontais :cite:`He.Zhang.Ren.ea.2016`. Nos anos seguintes, pesquisadores revisitaram cada peça desse pipeline, primeiro individualmente e depois em combinações sistemáticas de grande escala :cite:`He.Zhang.Zhang.ea.2019,wightman2021resnet`. A :numref:`tab_recipe_2015_2022` contrasta o baseline de 2015 com uma receita representativa do início da década de 2020; detalhamos e implementamos cada novo componente logo abaixo.

<!--en:a9e73cbd-->
:Uma receita para o ImageNet de 2015 e uma receita representativa de alta acurácia do início da década de 2020. A coluna mais recente não é um padrão universal; receitas fortes ainda variam conforme o modelo e o orçamento computacional.

<!--en:5025cb3a-->
| Ingrediente | Receita de 2015 | Receita de 2022 |

<!--en:7bd86666-->
| Otimizador | SGD com momento | AdamW ou LAMB; o SGD bem ajustado segue competitivo |

<!--en:f5c33644-->
| Escalonamento | Decaimento em degraus (dividir por 10 duas vezes) | Decaimento em cosseno com aquecimento linear |

<!--en:87e49180-->
| Aumento de dados | Recortes aleatórios, espelhamentos horizontais | RandAugment, Mixup, CutMix, apagamento aleatório |

<!--en:8548bff3-->
| Regularização | Decaimento de pesos | + suavização de rótulos, profundidade estocástica |

<!--en:0db7158c-->
| Duração | 90 épocas | 300 a 600 épocas |

<!--en:d1275538-->
| Pesos avaliados | Pesos finais | Média móvel exponencial dos pesos |

<!--en:bbf1305c-->
Duas observações são essenciais ao ler a :numref:`tab_recipe_2015_2022`. Primeiro, suas linhas interagem fortemente em vez de atuarem de forma isolada. Aumento de dados e regularização mais fortes tornam o objetivo de treinamento mais difícil de ajustar, o que por sua vez exige muito mais épocas de treinamento — explicando por que os escalonamentos de treinamento cresceram de 90 épocas para 300–600. A intensidade da regularização e a duração do treinamento precisam crescer juntas: acumular aumento pesado de dados em uma execução curta frequentemente *prejudica* a acurácia em comparação com uma receita mais leve.

<!--en:ace742e2-->
Segundo, a linha do otimizador reflete um conjunto ampliado de opções, e não uma regra única para todos os casos. Otimizadores adaptativos como o Adam (abordado integralmente no :numref:`chap_optimization`) normalizam o gradiente de cada parâmetro por uma estimativa móvel de sua magnitude, de modo que cada coordenada se atualiza aproximadamente na escala da taxa de aprendizado. Implementações clássicas incorporavam o decaimento de pesos ao gradiente antes desse reescalonamento, distorcendo inadvertidamente a penalidade. O *AdamW* :cite:`Loshchilov.Hutter.2019` desacopla o decaimento de pesos do passo adaptativo do gradiente, encolhendo cada peso diretamente por uma fração igual à taxa de aprendizado multiplicada pelo decaimento — uma correção limpa que tornou otimizadores adaptativos competitivos com o SGD bem ajustado em benchmarks de visão. (O LAMB é um parente para lotes grandes do AdamW. A ResNet-50 de 80.4% acima foi treinada com ele, por 600 épocas, com perda de entropia cruzada binária e sem média de pesos. Não precisaremos dele aqui.)

<!--en:fd526baf-->
## Implementando os Ingredientes

<!--en:98edfcd0-->
Cada ingrediente moderno leva apenas algumas linhas de código. Abaixo implementamos suavização de rótulos, escalonamentos em cosseno com aquecimento, Mixup, profundidade estocástica e média móvel exponencial de pesos. (Omitimos o RandAugment :cite:`cubuk2020randaugment`, que aplica sequências aleatórias de transformações padrão de imagem em uma intensidade ajustada, pois na prática ele é chamado como função de biblioteca de pré-processamento cujo valor reside no ajuste, e não na implementação.)

<!--en:b3b9e624-->
### Suavização de Rótulos

<!--en:c65e6b69-->
Sob a entropia cruzada padrão com alvos one-hot, a perda em um exemplo classificado corretamente continua caindo sem limite à medida que o logit da classe verdadeira cresce rumo a $+\infty$. Como nenhum conjunto finito de logits minimiza o objetivo, a rede é continuamente empurrada para uma confiança extrema e mal calibrada. A *suavização de rótulos* :cite:`Szegedy.Vanhoucke.Ioffe.ea.2016` contém esse efeito ao substituir o alvo rígido one-hot por uma distribuição suavizada que atribui peso $1-\epsilon$ à classe verdadeira $y$ e distribui $\epsilon$ uniformemente entre todas as $K$ classes. Escrevendo $p_k$ para as probabilidades softmax previstas, a perda por exemplo torna-se

<!--en:5e7af1ed-->
O primeiro termo é a entropia cruzada comum escalonada por $1-\epsilon$, enquanto o segundo penaliza empurrar qualquer probabilidade de classe para zero. A perda atinge seu mínimo em $p_y = 1-\epsilon+\epsilon/K$ e $p_k = \epsilon/K$ para $k \neq y$, o que corresponde a uma margem limpa e finita entre os logits. Veja o que acontece com uma predição correta e já confiante sob entropia cruzada sem suavização versus com suavização:

<!--en:5c2a9cce-->
Com $\epsilon = 0.1$, a perda salta de 0.0001 para 0.67. Para três classes, a menor perda suavizada possível é cerca de 0.29, atingida quando o logit vencedor supera os demais por aproximadamente 3.3. Uma margem de 10 é, portanto, penalizada como excesso de confiança, invertendo o gradiente para puxar logits extremos de volta a uma diferença moderada em vez de afastá-los ainda mais.

<!--en:67ba5751-->
### Escalonamentos em Cosseno com Aquecimento

<!--en:8df91990-->
Escalonamentos tradicionais em degraus mantêm a taxa de aprendizado constante por dezenas de épocas e depois a reduzem abruptamente por um fator de 10, introduzindo as épocas de queda como hiperparâmetros extras a ajustar. O padrão moderno :cite:`Loshchilov.Hutter.2016` já é conhecido desde a AlexNet (:numref:`sec_alexnet`): um *aquecimento* linear de 0 até a taxa de pico $\eta_0$ ao longo de $t_\textrm{w}$ passos, seguido por um *decaimento* suave de meio cosseno até 0 no passo $T$. Além de evitar divergência inicial, o aquecimento dá às estatísticas móveis da normalização em lote e aos momentos de otimizadores adaptativos tempo para estabilizarem antes que passos em escala total comecem, enquanto o decaimento em cosseno elimina completamente limiares abruptos de queda. Abaixo traçamos `step_decay` (30 épocas, com aquecimento de duas épocas) ao lado de `d2l.cosine_warmup` (45 épocas, aquecimento de três épocas) com 79 minilotes por época, correspondendo exatamente aos horizontes usados em nosso experimento mais adiante nesta seção.

<!--en:1c567062-->
### Mixup

<!--en:d8821c75-->
O *Mixup* :cite:`zhang2018mixup` regulariza um classificador treinando sobre combinações convexas de pares de exemplos de treinamento. Para cada minilote, ele amostra um coeficiente de mistura $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$ e pareia cada exemplo $i$ com um parceiro embaralhado aleatoriamente $j$, construindo

<!--en:b675a511-->
em que $\mathbf{y}_i$ e $\mathbf{y}_j$ são vetores de classe one-hot, de modo que $\tilde{\mathbf{y}}$ é uma distribuição alvo suave. Como a entropia cruzada é linear em sua distribuição alvo, a perda sobre $\tilde{\mathbf{y}}$ é igual à soma ponderada por $\lambda$ das entropias cruzadas contra $y_i$ e $y_j$, o que é mais simples e rápido de calcular. Incentivar as predições a interpolarem linearmente entre pares de treinamento desencoraja a memorização abrupta em torno de pontos individuais. Com valores típicos pequenos ($\alpha \in [0.1, 0.2]$), a distribuição Beta concentra-se perto de 0 e 1, deixando a maioria dos minilotes levemente perturbada enquanto mistura fortemente alguns poucos. Abaixo implementamos `mixup` usando um único $\lambda$ compartilhado por minilote e o salvamos em `d2l` para reúso na :numref:`sec_convnext`.

<!--en:5a3a29de-->
Para visualizar claramente o efeito, misturamos um minilote de peças de vestuário do Fashion-MNIST com $\alpha = 2$, o que concentra $\lambda$ perto de 0.5 (o treinamento usa um $\alpha$ muito menor). A linha superior mostra as imagens originais e a linha inferior mostra suas misturas sobrepostas.

<!--en:0ac1df1d-->
Como o Mixup cria duplas exposições fantasmagóricas que nunca ocorrem em fotografias reais, o *CutMix* :cite:`yun2019cutmix` faz a mistura espacialmente: ele recorta um patch retangular de uma imagem, cola-o sobre outra e mistura os rótulos proporcionalmente à área do patch, mantendo cada pixel localmente realista. Muitas receitas modernas de visão alternam aleatoriamente entre Mixup e CutMix de minilote em minilote (veja os exercícios abaixo).

<!--en:8d5fe393-->
### Profundidade Estocástica

<!--en:4faa31ef-->
Enquanto o dropout (:numref:`sec_dropout`) zera aleatoriamente ativações individuais durante o treinamento, a *profundidade estocástica* :cite:`huang2016stochasticdepth` descarta ramos residuais inteiros ao acaso: com probabilidade $p$, o ramo residual de um bloco é contornado para que o bloco transmita sua entrada diretamente adiante, treinando efetivamente um comitê de sub-redes mais rasas. Conexões residuais tornam isso seguro porque o atalho de identidade mantém o sinal sempre fluindo. Para um bloco que calcula $\mathbf{x} + f(\mathbf{x})$, a profundidade estocástica substitui o ramo por

<!--en:81025784-->
Assim como no dropout invertido, escalonar por $1/(1-p)$ mantém inalterada a saída esperada do ramo durante o treinamento, de modo que nenhum reescalonamento é necessário no momento da avaliação. Implementações modernas amostram $b$ de forma independente para cada exemplo no minilote (`drop_path` abaixo, salvo em `d2l` para a ConvNeXt). Criando uma subclasse de `d2l.Residual` (:numref:`sec_resnet`), descartamos o ramo residual imediatamente antes de somar o atalho; passando 1000 entradas aleatórias pelo bloco em modo de treinamento com $p = 0.5$, cerca de metade de todas as saídas deve coincidir identicamente com $\mathrm{ReLU}(\mathbf{x})$.

<!--en:245ba973-->
O MXNet mantém o modo de treinamento em um sinalizador global, e `npx.dropout` o lê quando a rede executa, inclusive dentro de uma rede hibridizada. A função `drop_path` no MXNet é um dropout com um sorteio por exemplo e, portanto, não recebe argumento `training`.

<!--en:e3bef312-->
Em arquiteturas profundas, a probabilidade de descarte $p$ tipicamente cresce linearmente de 0 no primeiro bloco até um pico de 0.1–0.5 no bloco mais profundo. Observe que o mascaramento por exemplo ainda avalia todos os ramos antes de zerar os exemplos descartados, regularizando sem acelerar o treinamento; a formulação original por minilote sorteia um único $b$ por bloco e pode pular completamente os ramos descartados para economizar processamento.

<!--en:51464ebd-->
### Calculando a Média dos Pesos

<!--en:1f45044f-->
A última linha da :numref:`tab_recipe_2015_2022` entrega generalização mais limpa a um custo extra praticamente nulo. Perto do final do treinamento, o ruído do minilote faz os parâmetros oscilarem em torno do fundo de uma bacia de baixa perda, de modo que tirar a média de iterados recentes aterrissa mais perto do centro da bacia do que qualquer checkpoint isolado. Enquanto a *média estocástica de pesos* (SWA) :cite:`Izmailov.Podoprikhin.Garipov.ea.2018` calcula uniformemente a média de instantâneos no final do treinamento, receitas modernas de visão costumam manter uma *média móvel exponencial* (EMA), exatamente a mesma recursão que a normalização em lote utiliza para suas estatísticas móveis (:numref:`sec_batch_norm`). Após cada passo do otimizador, uma *cópia sombra* $\bar{\theta}$ dos parâmetros treináveis incorpora os pesos mais recentes $\theta$ com decaimento $\rho$:

<!--en:707dbcc2-->
Parâmetros de $k$ passos atrás recebem peso $(1-\rho)\rho^k$, resultando em um horizonte efetivo de média de aproximadamente $1/(1-\rho)$ passos (100 passos para $\rho = 0.99$). A otimização continua atualizando $\theta$ normalmente, enquanto a avaliação substitui pelos parâmetros $\bar{\theta}$. (Como as estatísticas móveis da normalização em lote são buffers e não pesos treináveis, um exercício abaixo examina a melhor forma de combiná-las com pesos EMA.) Para ver a contrapartida na escolha de $\rho$, acompanhemos um único peso sintético que sobe de 0 a 1 ao longo de 50 passos e depois oscila com ruído em torno de 1.

<!--en:18a8712b-->
Em $\rho = 0.9$ (horizonte de ~10 passos), o peso sombra acompanha a rampa com atraso de cerca de 10 passos e depois amortece drasticamente o ruído. Em $\rho = 0.99$ (horizonte de ~100 passos), ele é ainda mais suave, mas fica tão atrasado que ainda permanece cerca de 20% abaixo de 1 após 200 passos. Isso ilustra a principal armadilha da EMA: sempre que $1/(1-\rho)$ é grande em comparação com a duração da execução, a cópia sombra fica atrás de pesos ainda em melhoria e tem desempenho inferior ao checkpoint final. Decaimentos muito grandes, como 0.999 ou 0.9999, pertencem portanto apenas a execuções longas de treinamento.

<!--en:c75ec7c4-->
## Duas Receitas em uma Única Rede

<!--en:2887d925-->
Vamos agora reunir essas peças e executar um teste direto em uma única arquitetura fixa: a ResNet-18 da :numref:`sec_resnet`, reconstruída a partir de `d2l.Residual` com a inicialização de He (:numref:`sec_numerical_stability`). Treinamos em um subconjunto aleatório de 10 000 imagens do Fashion-MNIST redimensionadas para $96 \times 96$ (compartilhado por ambas as receitas dentro de cada execução): usar menos exemplos de treinamento amplifica o papel da regularização enquanto mantém rápidos os experimentos repetidos. Ambas as receitas calculam seus escalonamentos por passo diretamente a partir de `lr` e `num_steps`.

<!--en:fea68a3a-->
Ambos os modelos compartilham exatamente a mesma arquitetura e divisão de treinamento enquanto alteram por completo a receita de otimização e regularização. A *Receita A* espelha a prática de 2015: SGD com momento 0.9, decaimento de pesos acoplado de $5 \times 10^{-4}$, taxa de aprendizado de pico de 0.05 com duas épocas de aquecimento linear seguidas por quedas de 10 vezes em 60% e 85% do treinamento, perda de entropia cruzada simples e 30 épocas. (O curto aquecimento de duas épocas é uma pequena estabilização moderna, introduzida para o SGD com minilotes grandes por :citet:`Goyal.Dollar.Girshick.ea.2017`: sem ele, o SGD com normalização em lote em 0.05 divergiu na época 1 em cerca de um terço de nossas execuções.) Nossa *receita moderna compacta* usa AdamW com decaimento de pesos de 0.05, taxa de aprendizado de pico de 0.002 com três épocas de aquecimento e decaimento em cosseno, suavização de rótulos ($\epsilon = 0.1$), Mixup ($\alpha = 0.2$) e 45 épocas (refletindo o horizonte mais longo exigido pela regularização moderna). Para manter o tempo de execução viável, ela omite RandAugment, CutMix, profundidade estocástica e EMA, testando um subconjunto enxuto do cardápio completo.

<!--en:f5fb9f2a-->
Não se deixe enganar pela diferença de 100 vezes entre os dois números de decaimento de pesos (0.05 vs. $5 \times 10^{-4}$). O encolhimento fracionário real por passo é a taxa de aprendizado multiplicada pelo decaimento de pesos: na taxa de pico, isso equivale a $0.002 \times 0.05 = 10^{-4}$ para o AdamW contra $0.05 \times 5 \times 10^{-4} = 2.5 \times 10^{-5}$ para o SGD — valor que o momento amplifica em até dez vezes, tornando o decaimento efetivo do SGD na verdade mais forte. Por fim, ambas as receitas avaliam a perda de validação usando entropia cruzada simples sobre imagens de validação não misturadas; a suavização de rótulos e o Mixup modificam apenas o objetivo de treinamento.

<!--en:78e3dda8-->
Primeiro treinamos a Receita A por 30 épocas e avaliamos na divisão completa de validação de 10 000 imagens.

<!--en:325c0fac-->
Em seguida, treinamos exatamente a mesma arquitetura no mesmíssimo subconjunto de treinamento por 45 épocas usando a receita moderna compacta.

<!--en:8a5de035-->
A :numref:`tab_recipe_results` apresenta a faixa de acurácia de validação ao longo de execuções repetidas (cada uma sorteando um novo subconjunto de 10 000 imagens, uma nova inicialização e uma nova ordem de minilotes).

<!--en:8c39c630-->
:A mesma ResNet-18 sob ambas as receitas (10 000 imagens de treinamento do Fashion-MNIST em $96 \times 96$; acurácia de validação, faixa ao longo de execuções repetidas).

<!--en:156e6023-->
| Receita | Épocas | Acurácia de validação |

<!--en:ce822964-->
| A (2015): SGD, aquecimento, decaimento em degraus | 30 | 89–90.5% |

<!--en:55920dc8-->
| Moderna compacta: AdamW, cosseno, suavização, Mixup | 45 | 90.5–91% |

<!--en:3710cf17-->
Em todas as execuções pareadas sobre o mesmo subconjunto de 10 000 imagens, `ModernRecipe` supera `ClassicRecipe` por 0.5–1.5 ponto percentual (mesmo omitindo RandAugment, CutMix, profundidade estocástica e EMA). Três lições práticas acompanham essa comparação:

<!--en:f3391242-->
1. **Comparações em pacote vs. ablações:** como otimizador, escalonamento, perda, aumento de dados e orçamento de épocas mudaram juntos, somente uma ablação um ingrediente por vez (Exercício :exref:`ex_training-recipes-ablation`) pode isolar qual ingrediente mais contribuiu — e, como as taxas ótimas de aprendizado diferem em $25\times$ entre o AdamW ($0.002$) e o SGD ($0.05$), qualquer troca de otimizador exige reajustar a taxa de aprendizado.

<!--en:6ca54307-->
2. **Nunca compare perdas brutas de treinamento entre receitas:** sob `ClassicRecipe`, a perda de treinamento despenca rumo a zero enquanto a perda de validação volta a subir para 0.4–0.5 conforme os logits ficam excessivamente confiantes; sob `ModernRecipe`, a perda de validação cai para abaixo de 0.4 enquanto a perda de treinamento permanece *maior* do que a perda de validação porque o Mixup e a suavização de rótulos avaliam um objetivo de treinamento suave e misturado.

<!--en:fc4d6290-->
3. **Lendo tabelas de classificação publicadas:** como apenas as receitas de treinamento deslocam uma ResNet-50 fixa em $>4$ pontos no ImageNet :cite:`wightman2021resnet`, uma reivindicação de 1 ponto sobre um baseline copiado de um artigo mais antigo confunde receita com arquitetura. Mesmo sob receitas equivalentes, o ruído do conjunto de teste e a ambiguidade de múltiplos objetos no ImageNet :cite:`Recht.Roelofs.Schmidt.ea.2019,beyer2020imagenetreal` fazem com que a transferência para detecção ou segmentação seja muitas vezes um teste mais nítido da qualidade da rede base do que diferenças inferiores a um ponto em acurácia top-1 no ImageNet.

<!--en:30ac03ff-->
## Resumo

<!--en:9f75b629-->
Entre 2015 e o início da década de 2020, as receitas de treinamento de redes convolucionais evoluíram em todos os eixos: otimizadores adaptativos com decaimento de pesos desacoplado (AdamW, LAMB), escalonamentos em cosseno com aquecimento, RandAugment/Mixup/CutMix, suavização de rótulos, profundidade estocástica, horizontes mais longos de treinamento e média móvel exponencial (EMA) de pesos. Uma receita desse tipo (LAMB, escalonamento em cosseno, RandAugment com Mixup e CutMix, profundidade estocástica, 600 épocas e sem média de pesos) elevou uma ResNet-50 inalterada de 76.1% para 80.4% no ImageNet. Cada ingrediente leva apenas algumas linhas de código, e um subconjunto compacto melhora de forma confiável a ResNet-18 em `FashionMNIST10k`. A seguir, a :numref:`sec_convnext` mantém fixa a receita moderna e moderniza a própria arquitetura da ResNet passo a passo.

<!--en:2294243a-->
## Exercícios

<!--en:73308c8d-->
1. **Entropia cruzada binária e Mixup.** :citet:`wightman2021resnet` treinam classificadores no ImageNet com entropia cruzada binária (tratando cada uma das $K$ classes como uma tarefa independente de classificação binária com sigmoide) em vez de entropia cruzada softmax de $K$ classes. Explique por que saídas sigmoides independentes combinam naturalmente com Mixup e CutMix quando uma imagem misturada contém objetos de duas classes distintas ao mesmo tempo.

<!--en:266b1851-->
1. [code] **CutMix.** O CutMix :cite:`yun2019cutmix` amostra $\lambda \sim \mathrm{Beta}(1, 1) = \mathrm{Uniform}(0, 1)$ e cola um patch retangular aleatório de uma imagem parceira embaralhada cobrindo uma fração alvo de área $1 - \lambda$. Implemente `cutmix` como substituto direto de `mixup`, misturando os rótulos one-hot pela fração *exata* de pixels mantidos após recortar o retângulo nas bordas da imagem. Treine `ModernRecipe` em `FashionMNIST10k` uma vez com CutMix no lugar de Mixup e outra vez alternando aleatoriamente entre Mixup e CutMix a cada minilote, e compare a acurácia de validação com a :numref:`tab_recipe_results`.

<!--en:7be79003-->
1. [code] **Horizonte de média de pesos (EMA).** Integre a classe `EMA` a `ModernRecipe` atualizando os pesos sombra após cada passo do otimizador e avaliando a acurácia de validação com os parâmetros sombra. Varra o decaimento $\rho \in \{0.9, 0.99, 0.999\}$ na :eqref:`eq_ema`. Relacione o $\rho$ de melhor desempenho ao horizonte efetivo $1/(1-\rho)$ e ao número total de passos ($45 \times 79 = 3{,}555$), e explique como as estatísticas móveis da normalização em lote devem ser tratadas ao avaliar pesos EMA.

<!--en:26db2a61-->
1. [code] **Ablação da receita um ingrediente por vez.** ● Na :numref:`tab_recipe_results`, `ModernRecipe` supera `ClassicRecipe` por 0.5–1.5 ponto percentual quando todos os cinco ingredientes mudam de uma só vez.
    1. Execute tanto `ClassicRecipe` quanto `ModernRecipe` cinco vezes em `FashionMNIST10k` para estimar o desvio padrão entre execuções da acurácia de validação.
    1. Partindo de `ModernRecipe`, reverta um ingrediente por vez para sua contrapartida em `ClassicRecipe`: (i) remova o Mixup, (ii) remova a suavização de rótulos, (iii) substitua o aquecimento com cosseno por `step_decay`, (iv) substitua o AdamW pelo SGD com momento (reajustando a taxa de aprendizado de pico para $0.05$) e (v) reduza o treinamento de 45 para 30 épocas. Quais mudanças individuais superam o piso de ruído entre execuções?
    1. Complete a tabela $2 \times 2$ de otimizador (SGD vs. AdamW) $\times$ escalonamento (`step_decay` vs. `cosine_warmup`) com Mixup e suavização de rótulos ativados. O otimizador e o escalonamento interagem?
   :exlabel:`ex_training-recipes-ablation`

<!--en:b10df53f-->
1. [code] **Profundidade estocástica na receita.** ● Nossa receita moderna compacta omitiu a profundidade estocástica. Adicione-a de volta a `ResNet18`:
    1. Estenda `StochasticResidual` para suportar blocos de redução de resolução com stride 2 e atalhos de $1 \times 1$, e construa `ResNet18` com probabilidades de descarte crescendo linearmente de $0$ no bloco 1 até $p_{\max}$ no bloco 8. Qual é o número esperado de ramos residuais ativos por passagem direta em função de $p_{\max}$?
    1. Varra $p_{\max} \in \{0.1, 0.2, 0.5\}$ sob `ModernRecipe` em `FashionMNIST10k` (em comparação com $p_{\max} = 0$). Por que uma rede rasa de 8 blocos se beneficia menos de um $p_{\max}$ grande do que uma rede de 50 ou 100 blocos?
    1. Implemente a variante por minilote de :citet:`huang2016stochasticdepth`, que sorteia uma única variável de Bernoulli $b$ por bloco e pula inteiramente a avaliação do ramo residual quando $b = 0$. Em $p_{\max} = 0.5$, compare a fração teórica de ramos pulados com a redução medida no tempo real de treinamento.

<!--en:1bf530dd-->
[Discussões](https://d2l.discourse.group/t/36761)

<!--en:8e1d1a79-->
Receitas Modernas de Treinamento para Redes Convolucionais<br>**AdamW · aquecimento com cosseno · suavização de rótulos · Mixup e CutMix · profundidade estocástica · média de pesos por EMA**

<!--en:967ae85e-->
::: {.slide title="Por Que Ganhos Relatados de Arquitetura São Muitas Vezes Ganhos de Receita"}

<!--en:41a9af55-->
[Motivação e Confundimento em Benchmarks]{.kicker}

<!--en:38eafcaf-->
- **A ResNet-50 contra-ataca (Wightman et al., 2021):** atualizar a receita de treinamento eleva uma ResNet-50 de 2015 *inalterada* de **$76.1\%$ para $80.4\%$** (+4.3 pontos) no ImageNet, usando LAMB, perda BCE, RandAugment/Mixup/CutMix e 600 épocas.

<!--en:ea9cc06f-->
- **Regra científica:** compare sempre arquiteturas sob receitas de treinamento equivalentes; um ganho de 1–2 pontos sobre um baseline não retreinado confunde receita com arquitetura.

<!--en:47d63efd-->
::: {.slide title="Evolução das Receitas de Treinamento em Visão (2015 vs. 2022)"}

<!--en:12640fed-->
[O Cardápio da Receita Moderna]{.kicker}

<!--en:620a13b1-->
- **Dados e passagem direta:** RandAugment + Mixup + CutMix + profundidade estocástica (`drop_path`).

<!--en:c48ef72c-->
- **Objetivo e otimizador:** suavização de rótulos ($\epsilon = 0.1$) + AdamW ou LAMB (decaimento de pesos desacoplado) + aquecimento linear e decaimento de meio cosseno ao longo de 300–600 épocas.

<!--en:eff40975-->
- **Checkpoint:** frequentemente uma média móvel exponencial (EMA) sombra $\bar{\boldsymbol{\theta}}_T$; a execução de $80.4\%$ da ResNet-50 não utilizou nenhuma.

<!--en:b09bebf5-->
::: {.slide title="Decaimento de Pesos Desacoplado no AdamW vs. SGD Acoplado"}

<!--en:9d99e476-->
[Mecânica do Otimizador]{.kicker}

<!--en:cf6dabdc-->
- **Por que L2 falha no Adam:** dividir $\lambda \boldsymbol{\theta}_t$ por $\sqrt{\hat{\mathbf{v}}_t}$ encolhe *menos* os pesos com gradientes grandes.

<!--en:e1d8c97f-->
- **Comparação entre otimizadores:** compare o decaimento fracionário por passo $\eta_0 \lambda$ ($0.002 \times 0.05 = 10^{-4}$ para o AdamW).

<!--en:ae58226a-->
::: {.slide title="Suavização de Rótulos: Delimitando as Margens Ótimas de Logits"}

<!--en:f2895473-->
[Regularização da Perda]{.kicker}

<!--en:4066a510-->
Sob a entropia cruzada one-hot padrão ($-\log p_y$), levar a perda a zero força o logit da classe verdadeira $z_y \to +\infty$, produzindo predições excessivamente confiantes e mal calibradas:

<!--en:0c324d55-->
- **Distribuição alvo suavizada:** a *suavização de rótulos* (Szegedy et al., 2016) atribui probabilidade $1 - \epsilon$ à classe verdadeira $y$ e distribui $\epsilon$ uniformemente entre todas as $K$ classes ($\epsilon / K$ cada):
  $$l_\epsilon(\mathbf{p}, y) = -(1 - \epsilon)\log p_y - \frac{\epsilon}{K} \sum_{k=1}^K \log p_k$$

<!--en:c63fe72c-->
- **Diferença ótima finita entre logits:** minimizada quando $p_y^* = 1 - \epsilon + \epsilon/K$ e $p_k^* = \epsilon/K$ ($k \neq y$), o que ocorre na margem finita exata de logits $z_y^* - z_k^* = \log\bigl(1 + \frac{K(1-\epsilon)}{\epsilon}\bigr)$ (por exemplo, $\approx 3.33$ para $K=3, \epsilon=0.1$).

<!--en:20733a37-->
- **Penalização do excesso de confiança:** nos logits $(10, 0, 0)$, $\epsilon=0.1$ eleva a perda de $0.0001$ para $0.67$, puxando logits extremos de volta:

<!--en:a4e33015-->
::: {.slide title="Decaimento em Degraus vs. Decaimento em Cosseno com Aquecimento Linear"}

<!--en:3f8bdcbc-->
[Escalonamentos de Taxa de Aprendizado]{.kicker}

<!--en:f56fcb4e-->
Traçar nosso escalonamento em degraus de 30 épocas ao lado do escalonamento em cosseno com aquecimento de 45 épocas ilustra por que receitas modernas abandonaram quedas discretas em degraus:

<!--en:cda8041a-->
- **Aquecimento ($0 \le t < t_{\textrm{w}}$):** eleva linearmente $\eta_t = \eta_0 \cdot (t / t_{\textrm{w}})$, deixando as estatísticas móveis da BatchNorm e os segundos momentos $\hat{\mathbf{v}}_t$ do AdamW se equilibrarem antes que ocorram passos completos.

<!--en:c2642ee2-->
- **Decaimento de meio cosseno ($t_{\textrm{w}} \le t \le T$):**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi(t - t_{\textrm{w}})}{T - t_{\textrm{w}}}\right)$$
  Elimina o ajuste de épocas de queda e decai suavemente até $0$ no passo $T$.

<!--en:dc7cd99a-->
::: {.slide title="Mixup e CutMix: Misturando Exemplos e Rótulos"}

<!--en:3593950d-->
[Aumento de Dados]{.kicker}

<!--en:f5eb25af-->
- **Combinações convexas ($\lambda \sim \mathrm{Beta}(\alpha, \alpha)$):** o Mixup mistura imagens inteiras; o CutMix cola um patch retangular de área $1-\lambda$ e mistura rótulos pela área.

<!--en:f8066232-->
::: {.slide title="Visualizando o Mixup e Contrastando com o CutMix"}

<!--en:71b43dec-->
[Geometria do Aumento de Dados]{.kicker}

<!--en:e1585c10-->
Durante o treinamento, $\alpha = 0.2$ concentra $\lambda$ perto de $0$ e $1$; abaixo traçamos $\alpha = 2.0$ ($\lambda \approx 0.5$) para que as misturas sobrepostas de peças de vestuário fiquem claramente visíveis:

<!--en:61e293f8-->
- **Fronteiras de decisão lineares:** força as predições da rede a fazerem transição linear entre classes em vez de oscilarem abruptamente fora da variedade de treinamento.

<!--en:5bb91583-->
- **CutMix (Yun et al., 2019):** como a mistura alfa global cria duplas exposições fantasmagóricas, o CutMix cola um patch retangular com fração de área $1 - \lambda$ de $\mathbf{x}_j$ sobre $\mathbf{x}_i$ e mistura os rótulos pela área exata do patch, preservando as estatísticas locais de pixels.

<!--en:67a18c6f-->
::: {.slide title="Profundidade Estocástica: Descartando Ramos Residuais Inteiros"}

<!--en:f8bf7148-->
[Regularização Estrutural]{.kicker}

<!--en:a5b18102-->
- **Comitê implícito de profundidades:** descarta ramos residuais inteiros por exemplo com escalonamento linear $p_\ell = (\ell/L)p_{\max}$.

<!--en:5cbb04ea-->
- **Preservação da esperança:** escalonar por $1/(1-p_\ell)$ mantém $\mathbb{E}[\mathbf{x}_{\ell+1}] = \mathbf{x}_\ell + f(\mathbf{x}_\ell)$, de modo que $b \equiv 1$ na avaliação.

<!--en:b313c488-->
::: {.slide title="Implementando e Verificando `drop_path`"}

<!--en:122bdc92-->
[Código de Profundidade Estocástica]{.kicker}

<!--en:0e46f917-->
::: {.slide title="Implementando e Verificando `drop_path` (cont.)"}

<!--en:122bdc92-2-->
[Código de Profundidade Estocástica]{.kicker}

<!--en:596e3671-->
Amostrar uma máscara de Bernoulli por exemplo (`shape = (B, 1, 1, 1)`) e passar 1000 entradas por `StochasticResidual(p=0.5)` confirma que metade dos exemplos contorna o ramo e iguala identicamente $\textrm{ReLU}(\mathbf{X})$:

<!--en:5de347cc-->
::: {.slide title="Média Móvel Exponencial (EMA) dos Pesos do Modelo"}

<!--en:9570a38b-->
[Média de Iterados]{.kicker}

<!--en:5bd29606-->
Perto da convergência, o ruído do minilote faz os iterados $\boldsymbol{\theta}_t$ do SGD/AdamW oscilarem pelas paredes de um vale plano da perda. Manter uma cópia sombra não treinável $\bar{\boldsymbol{\theta}}_t$ suaviza essa oscilação pela média:

<!--en:b95c5816-->
- **Atualização da EMA após cada passo do otimizador:**
  $$\bar{\boldsymbol{\theta}}_t \leftarrow \rho\,\bar{\boldsymbol{\theta}}_{t-1} + (1 - \rho)\,\boldsymbol{\theta}_t$$

<!--en:d2c9e65f-->
- **Horizonte efetivo de memória $1/(1-\rho)$:** o iterado $\boldsymbol{\theta}_{t-k}$ recebe peso $(1-\rho)\rho^k$.

<!--en:c8a46f64-->
- **Armadilha (horizonte vs. duração da execução):** em $\rho = 0.99$ (horizonte de $100$ passos), a trajetória sombra fica $20\%$ abaixo de uma rampa de 50 passos mesmo no passo 200. Escolha sempre $1/(1-\rho) \ll T$ (por exemplo, $\rho = 0.9999$ apenas para execuções com $>50{,}000$ passos).

<!--en:9b9ffadb-->
::: {.slide title="Experimento Controlado: Uma ResNet-18 sob Duas Receitas"}

<!--en:b2dd487e-->
[Comparação Direta]{.kicker}

<!--en:5ff67b96-->
- **Mesma ResNet-18 de 11.2M em `FashionMNIST10k`:** compara `ClassicRecipe` (30 ép., SGD $\eta_0=0.05$, quedas em degraus, CE 1-hot) com `ModernRecipe` (45 ép., AdamW $\eta_0=0.002$, aquecimento com cosseno, Mixup $0.2$, suavização de rótulos $0.1$).

<!--en:a31b360e-->
- **Resultado:** `ModernRecipe` vence todas as execuções pareadas por **+0.5 a +1.5 ponto percentual** ($90.5\text{--}91.0\%$ vs. $89.0\text{--}90.5\%$).

<!--en:c4ffaa83-->
::: {.slide title="Implementando Passos de Treinamento Clássicos vs. Modernos" except="tensorflow"}

<!--en:bf90e49c-->
[Implementação da Receita]{.kicker}

<!--en:1d35e97e-->
`ClassicRecipe` e `ModernRecipe` compartilham `ResNet18`, diferindo apenas em dois métodos:

<!--en:34f62700-->
::: {.slide title="Implementando as Receitas: Escalonamento e Decaimento de Pesos Acoplado" only="tensorflow"}

<!--en:bf90e49c-2-->
[Implementação da Receita]{.kicker}

<!--en:1d35e97e-2-->
`ClassicRecipe` e `ModernRecipe` compartilham `ResNet18`, diferindo apenas em dois métodos:

<!--en:399c317b-->
::: {.slide title="Implementando Passos de Treinamento Clássicos vs. Modernos" only="tensorflow"}

<!--en:9d4a1416-->
::: {.slide title="Trajetória de Referência: 30 Épocas da Receita Clássica A"}

<!--en:187bcb15-->
[Curva de Treinamento da Receita Clássica]{.kicker}

<!--en:6636b2c2-->
Sob `ClassicRecipe` (30 épocas, entropia cruzada sem suavização e sem Mixup), a perda de treinamento despenca rumo a zero enquanto a perda de validação volta a subir para $0.4\text{--}0.5$ conforme os logits ficam excessivamente confiantes:

<!--en:7fc5bb6f-->
::: {.slide title="Armadilha de Diagnóstico: Nunca Compare Perdas Brutas de Treinamento"}

<!--en:7d41d3bb-->
[Lendo Curvas de Receitas]{.kicker}

<!--en:596a47ef-->
Inspecionar as curvas de treinamento e validação de `ModernRecipe` revela uma armadilha de diagnóstico que confunde muitos profissionais:

<!--en:cf9543d0-->
- **Por que `train_loss > val_loss` sob `ModernRecipe`:** `train_loss` é avaliada sobre imagens misturadas com Mixup e alvos com suavização de rótulos (cujo mínimo teórico é delimitado bem acima de $0$), ao passo que `val_loss` é a entropia cruzada simples sobre imagens limpas não misturadas de validação.

<!--en:26cbd97e-->
- **Melhor calibração:** sob `ClassicRecipe`, a perda de treinamento atinge $\approx 0$ enquanto a perda de validação com excesso de confiança sobe de volta para $0.4\text{--}0.5$; `ModernRecipe` mantém a perda de validação abaixo de $0.4$.

<!--en:7dbd1c20-->
::: {.slide title="Lendo Tabelas de Classificação: Ablações e Mudança de Distribuição"}

<!--en:ca3f2751-->
[Metodologia de Benchmark]{.kicker}

<!--en:4178ac9b-->
- **1. Sempre reajuste a taxa de aprendizado ao trocar o otimizador:** AdamW ($\eta_0 = 0.002$) vs. SGD ($\eta_0 = 0.05$) diferem por $25\times$.

<!--en:6dcbe7d2-->
- **2. Mudança de distribuição no ImageNet-V2 (Recht et al., 2019):** reduz todos os modelos em $11\text{--}14\%$ mantendo linearmente os rankings relativos.

<!--en:d3cba3a4-->
- **3. Transferência para tarefas finais:** quando a acurácia top-1 no ImageNet se aproxima do seu piso multirrótulo, teste redes base em detecção e segmentação no COCO.

<!--en:c5697f19-->
::: {.slide title="Teste de Conceitos: Logits Suavizados, EMA e Decaimento de Pesos"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:e2a1fdec-->
Teste seu domínio da mecânica das receitas modernas com estes três cálculos:

<!--en:e442ab94-->
1. **Diferença ótima de logits sob suavização de rótulos:** para $K = 10$ classes e $\epsilon = 0.1$, que probabilidade $p_y^*$ a suavização de rótulos atribui à classe verdadeira, que probabilidade $p_k^*$ a cada uma das 9 classes incorretas e qual é a diferença ótima de logits $z_y^* - z_k^* = \log(p_y^* / p_k^*)$?

<!--en:ffe9ea88-->
2. **Horizonte da EMA vs. número de épocas:** em nossa execução de 45 épocas em `FashionMNIST10k` ($79$ passos/época, $T = 3{,}555$ passos totais), sobre quantas épocas uma EMA com $\rho = 0.999$ calcula a média, e por que isso pode prejudicar a acurácia final de validação?

<!--en:d6f3adc5-->
3. **Armadilha de EMA + BatchNorm:** ao substituir pelos pesos sombra $\bar{\boldsymbol{\theta}}$ da EMA no momento da avaliação, por que as estatísticas móveis $(\hat{\mu}, \hat{\sigma}^2)$ da BatchNorm podem ficar ligeiramente desalinhadas, e como isso é corrigido?

<!--en:557b98b6-->
**Respostas:**

<!--en:fa7dfd6c-->
1. $p_y^* = 1 - 0.1 + 0.1/10 = 0.91$, e $p_k^* = 0.1/10 = 0.01$ para cada uma das outras 9 classes. A diferença ótima de logits é $\log(0.91 / 0.01) = \log(91) \approx \mathbf{4.51}$ (vs. $\infty$ sem suavização).

<!--en:7e314645-->
2. A janela efetiva é de $1/(1 - 0.999) = 1{,}000$ passos $\approx \mathbf{12.7\text{ epochs}}$ (mais de um terço de toda a execução de 45 épocas), puxando a média de volta para pesos iniciais subtreinados.

<!--en:3b92e61b-->
3. Os buffers `moving_mean` e `moving_var` da BatchNorm foram acumulados usando os pesos ativos $\boldsymbol{\theta}_t$ com $\rho_{\text{BN}} = 0.9$ (janela de 10 passos), e não os pesos suavizados $\bar{\boldsymbol{\theta}}_t$. Mantenha cópias sombra EMA dos buffers da BN ou execute uma passagem direta sobre lotes de treinamento com $\bar{\boldsymbol{\theta}}$ congelado para recalcular estatísticas atualizadas da BN.

<!--en:489f0ab3-->
::: {.slide title="Resumo: Principais Conclusões sobre Receitas Modernas de Treinamento"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:08d2d255-->
| Ingrediente | Formulação matemática | Papel prático e regra de ajuste |

<!--en:39bd2fd3-->
| **AdamW** | $\boldsymbol{\theta}_{t+1} = (1 - \eta_t \lambda)\boldsymbol{\theta}_t - \eta_t \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | Desacopla o encolhimento de pesos $\eta_t \lambda$ da normalização adaptativa do gradiente; taxa de aprendizado base $\sim 25\times$ menor do que no SGD |

<!--en:d9fa35ad-->
| **Aquecimento com cosseno** | Rampa linear $0 \to \eta_0$ ao longo de $t_{\textrm{w}}$, depois $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | Evita divergência inicial na BN/Adam e elimina o ajuste de limiares de queda em degraus |

<!--en:8b1ff5e7-->
| **Suavização de rótulos** | $l_\epsilon = -(1-\epsilon)\log p_y - \frac{\epsilon}{K}\sum_k \log p_k$ | Delimita a diferença ótima de logits em $\log(1 + K(1-\epsilon)/\epsilon)$, melhorando a calibração |

<!--en:82cac13a-->
| **Mixup / CutMix** | $\tilde{\mathbf{x}} = \lambda \mathbf{x}_i + (1-\lambda)\mathbf{x}_j$, $\tilde{\mathbf{y}} = \lambda \mathbf{y}_i + (1-\lambda)\mathbf{y}_j$ | Regulariza caminhos entre classes; exige horizontes mais longos de treinamento (300–600 épocas no ImageNet) |

<!--en:6fb2a641-->
| **Profundidade estocástica** | $\mathbf{x} + \frac{b}{1-p}f(\mathbf{x})$ com $b \sim \mathrm{Bernoulli}(1-p)$ por exemplo | Descarta ramos residuais inteiros durante o treinamento; $p_\ell$ cresce linearmente de $0$ até $p_{\max}$ com a profundidade |

<!--en:23b98033-->
| **EMA de pesos** | $\bar{\boldsymbol{\theta}}_t \leftarrow \rho \bar{\boldsymbol{\theta}}_{t-1} + (1-\rho)\boldsymbol{\theta}_t$ | Amortece oscilações no final do treinamento sem custo na inferência; mantenha o horizonte $1/(1-\rho) \ll T$ |

<!--en:ed404131-->
# Geração Condicional

<!--en:e739237a-->
Os geradores na :numref:`sec_basic_gan` e na :numref:`sec_dcgan` são *incondicionais*: eles sorteiam amostras aleatórias da distribuição marginal dos dados $p(x)$ sem nenhum meio de especificar uma classe desejada, um prompt de texto ou uma imagem de entrada. Pouco depois do artigo original das GANs, :citet:`Mirza.Osindero.2014` introduziram as *GANs condicionais* (cGANs) ao fornecer uma variável de condicionamento $c$ tanto ao gerador $G(z, c)$ quanto ao discriminador $D(x, c)$.

<!--en:2b358c20-->
Nesta seção, abordamos três questões:

<!--en:1b4716f0-->
1. Que objetivo a formulação condicional otimiza e o que seu crítico ótimo estima?

<!--en:2485cd2c-->
2. Como a variável de condicionamento $c$ deve ser incorporada às arquiteturas do gerador e do discriminador?

<!--en:6a67092f-->
3. Como avaliamos um gerador condicional separadamente quanto ao alinhamento com a condição, à fidelidade das amostras e à diversidade intraclasse?

<!--en:b3c7601a-->
Ilustramos esses conceitos treinando e avaliando um gerador condicional por classe nas 10 classes do CIFAR-10.

<!--en:0ce06c5c-->
## O Objetivo Condicional

<!--en:4f64c329-->
### O Crítico Condicional Ótimo

<!--en:54935a72-->
Sejam pares dado–condição $(x, c) \sim p(x, c)$ sorteados da distribuição conjunta dos dados, em que $c$ pode ser um rótulo discreto de classe, um embedding de texto ou uma imagem. Para igualar a marginal da condição $p(c)$, amostramos $c \sim p(c)$ dos dados reais e geramos $x' = G(z, c) \sim q(\cdot \mid c)$, induzindo a distribuição conjunta gerada $q(x, c) = p(c)\,q(x \mid c)$. O objetivo condicional de perda logarítmica aplica a formulação clássica de perda logarítmica binária (:numref:`sec_basic_gan`) aos pares $(x, c)$:

<!--en:20a56e03-->
Como a otimização pontual sobre $D(x, c)$ é idêntica à dedução incondicional no espaço produto $\mathcal{X} \times \mathcal{C}$, o crítico condicional ótimo é o logaritmo da razão entre as densidades conjuntas, no qual a marginal compartilhada $p(c)$ se cancela:

<!--en:f356be1b-->
Assim, para cada condição $c$, o crítico ótimo calcula o logaritmo da razão de densidades entre as distribuições condicionais $p(\cdot \mid c)$ e $q(\cdot \mid c)$. Substituir $D^\star(x, c)$ de volta na :eqref:`eq_gan_cond_V` resulta na divergência de Jensen–Shannon condicional esperada:

<!--en:c0b2e78e-->
Essa expressão atinge seu mínimo global $-2\log 2$ se e somente se $q(\cdot \mid c) = p(\cdot \mid c)$ para toda condição $c$ com $p(c) > 0$.

<!--en:6c81ef3a-->
### Correspondência Condicional versus Marginal

<!--en:79313072-->
Igualar cada fatia condicional $q(\cdot \mid c) = p(\cdot \mid c)$ é estritamente mais forte do que igualar a distribuição marginal das imagens $q(x) = p(x)$. Por exemplo, suponha que um gerador para o CIFAR-10 produza imagens realistas, mas desloque todos os rótulos de classe ciclicamente ($q(\cdot \mid c) = p(\cdot \mid c + 1)$). Como todas as 10 classes têm a mesma probabilidade a priori $p(c) = 1/10$, sua distribuição marginal de imagens $q(x)$ coincide exatamente com $p(x)$, atingindo a divergência incondicional mínima $\mathrm{JS}(p(x), q(x)) = 0$. No objetivo condicional da :eqref:`eq_gan_cond_value`, contudo, cada fatia é comparada com uma classe incorreta ($\mathrm{JS}(p(\cdot \mid c), p(\cdot \mid c+1)) \approx \log 2$), produzindo uma divergência condicional próxima do máximo (Exercício :exref:`ex_conditional-verify-decomposition-eqref-eq`).

<!--en:8e6a9bfe-->
Em sentido inverso, observe que cada condição $c$ é ponderada por sua frequência a priori $p(c)$ na :eqref:`eq_gan_cond_value`: uma condição rara com probabilidade $p(c) = \epsilon$ contribui com no máximo $2\epsilon \log 2$ para o objetivo, de modo que conjuntos de dados desbalanceados frequentemente exigem amostragem balanceada por classe para impedir que o gerador ignore classes raras.

<!--en:e71cd5ff-->
## Arquiteturas de Condicionamento

<!--en:b4a755be-->
### Três Mecanismos de Condicionamento

<!--en:1489fc3c-->
A :numref:`fig_gan_conditioning` ilustra as três formas principais de fornecer uma condição $c$ a um gerador ou discriminador:

<!--en:2cac0d6b-->
1. *Concatenação* :cite:`Mirza.Osindero.2014` incorpora $c$ em um vetor $e_c$ e o concatena com o vetor latente $z$ (ou faz broadcast e o concatena com mapas espaciais de características).

<!--en:f9729191-->
2. *Modulação de características* escala e desloca cada canal de um mapa intermediário de características $h$ por meio de funções aprendidas de $c$: $a(c) \odot h + b(c)$. Quando $h$ é normalizado antes, obtém-se a *normalização em lote condicional* :cite:`De-Vries.Strub.Mary.ea.2017,Brock.Donahue.Simonyan.2019` (ou AdaIN / FiLM), que injeta a condição em todas as resoluções do gerador.

<!--en:6a3fc184-->
3. *Cabeça discriminadora de projeção* :cite:`Miyato.Koyama.2018` calcula o produto interno entre um embedding de classe $e_c$ e o vetor de características agregadas $\phi(x)$ do discriminador, somando uma pontuação incondicional $\psi_0(x)$.

<!--en:bd62b65d-->
![Três mecanismos de condicionamento para GANs. Esquerda: a concatenação anexa um embedding $e_c$ à entrada ou ao mapa de características. Centro: a modulação de características aplica uma escala e um deslocamento por canal dependentes da condição, $a(c) \odot h + b(c)$. Direita: a cabeça discriminadora de projeção calcula $e_c^\top \phi(x) + \psi_0(x)$.](../img/mdl-gan-conditioning.svg)

<!--en:fb0a902f-->
A seguir, implementamos `Modulate` com tabelas de embeddings de escala e deslocamento por classe inicializadas em $a(c) = 1$ e $b(c) = 0$ (o mapeamento identidade), e verificamos que um passo de gradiente na classe 3 atualiza apenas a linha 3 das tabelas de embeddings.

<!--en:2a668a57-->
Antes de executar a camada, podemos prever duas coisas. Na inicialização, a saída deve ser igual à entrada, qualquer que seja a classe. E um passo de gradiente em um lote que solicita apenas a classe 3 (gato, na ordem do CIFAR-10 usada abaixo) deve alterar a linha 3 de cada tabela e nenhuma outra, pois uma consulta de embedding propaga gradiente apenas para as linhas lidas. A verificação dá um passo desse tipo em direção ao alvo sintético $2h + 1$.

<!--en:d4edd026-->
### Deduzindo a Cabeça de Projeção via Regra de Bayes

<!--en:d143b536-->
Aplicar a regra de Bayes $p(x \mid c) = p(c \mid x)p(x)/p(c)$ ao numerador e ao denominador da :eqref:`eq_gan_cond_dstar` (com distribuição a priori compartilhada $p(c)$) decompõe o crítico condicional ótimo em dois termos:

<!--en:aaed50b8-->
O primeiro termo mede o *alinhamento de classe* (o logaritmo da razão entre as probabilidades a posteriori de classe real e gerada em $x$), enquanto o segundo mede o *realismo incondicional da amostra*. Se modelarmos ambas as distribuições a posteriori de classe como classificadores softmax sobre uma representação compartilhada de características $\phi(x)$, isto é, $p(c \mid x) \propto \exp(u_c^\top \phi(x))$ e $q(c \mid x) \propto \exp(w_c^\top \phi(x))$, o logaritmo da razão entre elas é $(u_c - w_c)^\top \phi(x)$ mais uma diferença de log-partição independente de $c$. Absorver a diferença de log-partição e $\log(p(x)/q(x))$ em uma única cabeça escalar $\psi_0(x)$ e definir $e_c = u_c - w_c$ produz o *discriminador de projeção* de :citet:`Miyato.Koyama.2018` (Exercício :exref:`ex_conditional-projection-derivation-modeled-both`; compare com a GAN com classificador auxiliar no Exercício :exref:`ex_conditional-auxiliary-classifier-bias`):

<!--en:c8f97d50-->
## Geração Condicional por Classe no CIFAR-10

<!--en:5170f39f-->
Treinamos agora um gerador condicional por classe nas 50 000 imagens rotuladas de treinamento de $32 \times 32$ do CIFAR-10 (5000 por classe, carregadas via `d2l.load_cifar10_arrays`).

<!--en:51e47f10-->
### Gerador Condicional e Crítico de Projeção

<!--en:07c14769-->
Estendemos `d2l.Generator` e `d2l.Discriminator` (:numref:`sec_dcgan`) na resolução $32 \times 32$:

<!--en:f811f55b-->
- `CondGenerator` passa um embedding de classe 64D de variância unitária expandido por broadcast para $4 \times 4 \times 64$ na entrada `extra` do gerador (o Exercício :exref:`ex_conditional-modulated-generator` compara essa concatenação na entrada com camadas `Modulate` por bloco).

<!--en:6221a3fa-->
- `ProjectionCritic` soma espacialmente o mapa de características $4 \times 4$ `self.phi(x)` para obter $\phi(x)$ e calcula $e_c^\top \phi(x) + \psi_0(\phi(x))$ (:eqref:`eq_gan_cond_projection`), inicializando $e_c = 0$ para que o crítico comece como um discriminador incondicional.

<!--en:6a749dc1-->
O inicializador padrão de `nnx.Embed` sorteia elementos com desvio padrão igual a um sobre a raiz quadrada da largura do embedding — um oitavo aqui —, de modo que o código solicita variância unitária explicitamente.

<!--en:a72af257-->
`ProjectionCritic` implementa a :eqref:`eq_gan_cond_projection`. O método `phi` da classe base retorna o mapa de características $4 \times 4$ após a convolução de mistura; somá-lo sobre as posições fornece $\phi(x)$. Uma cabeça linear sobre $\phi(x)$ produz $\psi_0(x)$ e substitui a cabeça base, que lia o mapa achatado, enquanto uma tabela armazena um embedding $e_c$ por classe. A tabela começa em zero, de modo que o crítico inicia como um crítico incondicional e aprende o termo de rótulo a partir dos dados.

<!--en:9d02a473-->
### Treinando com Pares da Mesma Classe

<!--en:5d6ec6c9-->
Treinamos com `d2l.train_r3gan` (:numref:`sec_dcgan`) por 15 000 passos usando tamanho de lote 128 e peso da penalidade de gradiente $\gamma = 0.5$. Em cada minilote, as imagens geradas são condicionadas exatamente nos rótulos de classe $y$ do minilote real, de modo que a perda de pareamento relativístico $\log \sigma(D(x, c) - D(x', c))$ compara sempre uma imagem real e uma imagem gerada da *mesma* classe $c$. Observe que, como as comparações ocorrem puramente dentro de cada classe, $D(x, c)$ é invariante a deslocamentos a menos de uma constante aditiva independente $\zeta_c$ por classe (Exercício :exref:`ex_conditional-critic-classifier`); a acurácia de ranqueamento pareado registrada fora da amostra $\hat P(D(x, c) > D(x', c))$ em 512 pares de teste é invariante a esses deslocamentos por classe.

<!--en:d32ff5a8-->
Calculamos a média dos registros ao longo dos últimos 5000 passos, e a da acurácia de pares também ao longo dos primeiros 2000.

<!--en:27fd4e53-->
Traçar as trajetórias completas de `loss_D`, `loss_G` e da acurácia fora da amostra `accuracy` ao longo de todos os 15 000 passos mostra quão rapidamente o crítico de projeção e o gerador condicional entram em um jogo estacionário:

<!--en:4d181d02-->
Após um transitório inicial, a perda de pareamento do crítico se estabiliza perto de $0.52$ (abaixo de $\log 2 \approx 0.69$) e a acurácia de ranqueamento de pares da mesma classe fora da amostra se acomoda em torno de $0.80$.

<!--en:99eed541-->
### Amostras Condicionadas por Classe

<!--en:04f38785-->
A seguir, geramos 9 amostras para cada uma das 10 classes do CIFAR-10 a partir de `ema_G`.

<!--en:48639466-->
Cada painel $3 \times 3$ reflete as características visuais da classe solicitada (p. ex., céu azul e água para aviões e navios, folhagem verde para sapos e cervos, fundos de estrada para automóveis e caminhões), variando pose e cor ao longo dos 9 sorteios latentes.

<!--en:cb526ed2-->
## Avaliando um Gerador Condicional

<!--en:64c5d380-->
Um gerador condicional pode falhar ao longo de três eixos distintos:

<!--en:7056caee-->
1. *Classe errada* (baixo alinhamento com a condição),

<!--en:d2f76664-->
2. *Imagens pouco realistas* (baixa fidelidade das amostras), ou

<!--en:f6058389-->
3. *Falta de diversidade intraclasse* (perda de modas dentro de cada classe).

<!--en:78fb2bb0-->
Como resumido na :numref:`tab_gan_cond_failures`, nenhuma métrica isolada captura os três modos de falha. Combinamos, portanto, um *classificador árbitro* (que mede o alinhamento de classe) com distâncias marginais de características (FD e $\mathrm{MMD}^2$) e com precisão e revocação $K$-NN *por classe*.

<!--en:facee8cb-->
:Sensibilidade das métricas de avaliação aos modos de falha na geração condicional.

<!--en:d36f18a9-->
| modo de falha | alinhamento de classe | FD marginal, $\mathrm{MMD}^2$ | precisão por classe | revocação por classe |

<!--en:230c9e5b-->
| classe errada | detecta | cego | detecta | detecta |

<!--en:1c44a041-->
| baixa fidelidade de imagem | parcial | detecta | detecta | parcial |

<!--en:a8524791-->
| baixa diversidade intraclasse | cego (pode recompensar) | detecta | cego (pode recompensar) | detecta |

<!--en:bab203cd-->
### Classificador Árbitro e Alinhamento de Classe

<!--en:1eb61772-->
Treinamos o classificador de 3 blocos para o CIFAR-10 `d2l.FeatureCNN` (:numref:`sec_dcgan`) por 15 épocas como nosso árbitro independente (atingindo $\sim 78\%$ de acurácia de teste) e usamos tanto suas previsões de classe quanto sua penúltima camada de características 128D.

<!--en:917af285-->
Geramos 500 imagens por classe a partir de `ema_G` e comparamos a acurácia de classificação do árbitro nas imagens geradas (*alinhamento*) com sua acurácia nas imagens reais de teste de cada classe.

<!--en:20f4dc22-->
Tabular `align` ao lado da acurácia do árbitro `cls_acc` nas imagens reais de teste para cada uma das 10 classes mostra quão bem `ema_G` respeita o rótulo de classe solicitado:

<!--en:7c9f67de-->
O alinhamento médio de classe nas 10 classes é de $0.72\text{--}0.74$, apenas $4\text{--}6$ pontos percentuais abaixo da acurácia do árbitro nas imagens reais de teste do CIFAR-10 ($0.78$).

<!--en:3ae56a00-->
### Fidelidade e Diversidade Intraclasse

<!--en:d855dd35-->
Em seguida, dividimos as 1000 imagens de teste por classe em um conjunto de referência de 500 imagens (`f_real`) e um conjunto de piso real de 500 imagens (`f_real2`), e calculamos a FD marginal e o $\mathrm{MMD}^2$ (`d2l.fid_score`, `d2l.kid_score`), bem como a precisão e a revocação $K$-NN por classe (`d2l.precision_recall` com $K = 3$).

<!--en:985d3d63-->
Comparamos agora a distância marginal de características (`d2l.fid_score`) e a MMD quadrática (`d2l.kid_score`) em relação ao conjunto de referência `f_real` para o piso real de teste `f_real2` e para ambos os sorteios gerados (`f_gen`, `f_gen2`), verificando também a fração de valores brutos de pixel `out_of_range`:

<!--en:08ac7b78-->
Na FD, o conjunto gerado fica de dez a doze vezes mais distante da referência do que o piso real, e o segundo sorteio altera a FD em menos de um décimo, de modo que a distância pertence ao gerador, e não ao sorteio. No $\mathrm{MMD}^2$, o piso permanece em zero dentro de seu ruído e o conjunto gerado fica em cerca de 0.11. Cerca de um valor bruto em cem cai fora de $[-1, 1]$ antes do truncamento, de modo que o truncamento altera poucos pixels e esconde pouco.

<!--en:fc910fb2-->
As distâncias condensam toda diferença em um único número. A precisão e a revocação por classe separam dois tipos de diferença: imagens geradas diferentes de qualquer imagem real de sua classe e imagens reais diferentes de qualquer imagem gerada. Em torno de cada vetor de características, trace uma bola que alcance seu terceiro vizinho mais próximo dentro de seu próprio conjunto (:numref:`subsec_gan_precision_recall`). A *precisão* é a fração de imagens geradas da classe $c$ que caem dentro de alguma bola real da classe $c$, e a *revocação* é a fração de imagens reais da classe $c$ que caem dentro de alguma bola gerada. A célula calcula ambas para cada classe contra a referência, imprime suas médias entre as classes e a pior classe, e termina com a variância intraclasse das características, isto é, a variância das características dentro de cada classe tirada em média sobre características e classes.

<!--en:7d35c04e-->
A precisão por classe é na verdade *maior* para as imagens geradas ($0.90$) do que para o piso real ($0.85$), indicando que as características geradas ficam bem no interior dos agrupamentos reais de cada classe, ao passo que a revocação por classe é substancialmente menor ($0.58$ vs. $0.83$, acompanhada de uma variância intraclasse de características ~20% menor), mostrando que o gerador se concentra perto das modas de cada classe em vez de cobrir toda a sua diversidade.

<!--en:5d356e2d-->
### Um Baseline de Protótipos Próximos ao Centroide

<!--en:7f22bbd9-->
Para ver por que alto alinhamento e alta precisão podem mascarar a falta de diversidade, construímos um *baseline de protótipos* selecionando as 100 imagens do piso real por classe cujas características ficam mais próximas do centroide da classe, comparando-as com 100 imagens aleatórias do piso real e 100 imagens geradas por classe.

<!--en:230c5340-->
Como previsto na :numref:`tab_gan_cond_failures`, os protótipos mais próximos do centroide atingem alinhamento quase perfeito (cerca de $0.9$, superior ao de imagens reais aleatórias) e precisão elevada (cerca de $0.97$), mas sofrem forte degradação na revocação (abaixo de $0.4$ vs. cerca de $0.85$) e FD pior (cerca de $3$ vs. $0.43$), pois sua covariância de características foi artificialmente contraída. O *truque de truncamento* da BigGAN troca deliberadamente revocação por maior precisão e alinhamento ao truncar a distribuição latente $z$ em direção a zero (Exercício :exref:`ex_conditional-biggan-s-truncation-trick`).

<!--en:30ac03ff-->
## Resumo

<!--en:52809c78-->
Condicionar tanto o gerador $G(z, c)$ quanto o crítico $D(x, c)$ em $c \sim p(c)$ produz o crítico ótimo por fatia $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ e minimiza a divergência condicional esperada $\mathbb{E}_{c \sim p(c)}[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$. Aplicar a regra de Bayes decompõe $D^\star(x, c)$ em um termo de alinhamento de classe $\log(p(c \mid x)/q(c \mid x))$ e um termo de realismo incondicional $\log(p(x)/q(x))$, motivando a cabeça discriminadora de projeção $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$ :cite:`Miyato.Koyama.2018`. Avaliar um gerador condicional exige separar o alinhamento com a condição (via um classificador árbitro independente), a fidelidade das amostras (precisão por classe) e a diversidade intraclasse (revocação por classe e distâncias de características). Sem uma métrica de revocação, um gerador que emite apenas protótipos canônicos de classe pode obter alto alinhamento no classificador e alta precisão enquanto colapsa a diversidade intraclasse.

<!--en:2294243a-->
## Exercícios

<!--en:db791930-->
1. [code] **Duas fatias gaussianas com densidades conhecidas.** Seja $c \in \{1, 2\}$ equiprovável com $p(\cdot \mid 1) = \mathcal{N}(-2, 1)$ e $p(\cdot \mid 2) = \mathcal{N}(2, 1)$, e suponha $q(\cdot \mid 1) = \mathcal{N}(0, 1)$ enquanto $q(\cdot \mid 2) = \mathcal{N}(2, 1)$.
    1. Calcule o valor teórico da :eqref:`eq_gan_cond_value` por quadratura numérica 1D.
    1. Treine um pequeno crítico MLP sobre $(x, \text{one\_hot}(c))$ para maximizar a :eqref:`eq_gan_cond_V`, verifique que seu objetivo convergido coincide com o do item (a) e trace $D(x, c)$ em comparação com o logaritmo exato da razão de densidades da :eqref:`eq_gan_cond_dstar` em ambas as fatias.
    1. Suponha agora que o gerador troque as duas classes: $q(\cdot \mid 1) = \mathcal{N}(2, 1)$ e $q(\cdot \mid 2) = \mathcal{N}(-2, 1)$. Calcule tanto o valor condicional da :eqref:`eq_gan_cond_value` quanto o valor marginal incondicional (ignorando $c$) e verifique por treinamento.
   :exlabel:`ex_conditional-verify-decomposition-eqref-eq`

<!--en:7d7c767b-->
1. **Expressividade da cabeça discriminadora de projeção.** A dedução da :eqref:`eq_gan_cond_projection` supôs um mapa de características compartilhado $\phi(x)$ tanto para $p(c \mid x)$ quanto para $q(c \mid x)$.
    1. Se $p(c \mid x) \propto \exp(u_c^\top \phi_p(x))$ e $q(c \mid x) \propto \exp(w_c^\top \phi_q(x))$ usarem mapas de características distintos, mostre que o crítico ótimo resultante ainda tem a forma de projeção da :eqref:`eq_gan_cond_projection` sobre o vetor de características concatenado $(\phi_p(x), \phi_q(x))$.
    1. Para $K$ classes discretas, mostre que *qualquer* função $D(x, c)$ pode ser escrita na forma $e_c^\top \phi(x) + \psi_0(x)$ sempre que $\dim(\phi(x)) \geq K$.
   :exlabel:`ex_conditional-projection-derivation-modeled-both`

<!--en:ef429280-->
1. [short-code] **Usando o crítico de projeção como classificador.** O crítico de projeção treinado `net_D` atribui dez pontuações $S_{ic} = D(x_i, c)$ a cada imagem $x_i$.
    1. Use a :eqref:`eq_gan_cond_bayes` para expressar $D^\star(x, c) - D^\star(x, c')$ em função de $p(c \mid x)$ e $q(c \mid x)$. Por que $\arg\max_c D^\star(x, c)$ difere do classificador de Bayes $\arg\max_c p(c \mid x)$?
    1. Como o pareamento da mesma classe deixa um deslocamento arbitrário por classe $\zeta_c$ em $D(x, c)$, estime $\hat\zeta_c$ como a pontuação média do crítico nas imagens geradas da classe $c$ e compare a acurácia de classificação em `test_X` de $\arg\max_c S_{ic}$ bruto versus $\arg\max_c (S_{ic} - \hat\zeta_c)$ corrigido pelo deslocamento.
    1. Por que a acurácia do crítico corrigido pelo deslocamento deve se aproximar do palpite aleatório ($1/10$) à medida que $q(\cdot \mid c) \to p(\cdot \mid c)$?
   :exlabel:`ex_conditional-critic-classifier`

<!--en:26eefb5b-->
1. [code] **Gerador modulado versus concatenação na entrada.** ● Construa um gerador condicional no qual a informação de classe entre por meio de uma camada `Modulate` após cada bloco convolucional, em vez de concatenação na entrada.
    1. Na inicialização ($a(c) = 1, b(c) = 0$), a saída do gerador modulado independe de $c$. Acompanhe como gradientes não nulos em relação a $a(c)$ e $b(c)$ surgem já no primeiro passo do gerador a partir do crítico de projeção.
    1. Treine tanto o gerador modulado quanto `CondGenerator` por 4000 passos em duas sementes cada, e compare seu alinhamento médio de classe e sua revocação por classe.
   :exlabel:`ex_conditional-modulated-generator`

<!--en:a6b90c4f-->
1. [code] **O truque de truncamento e a contrapartida precisão–revocação.** O truque de truncamento :cite:`Brock.Donahue.Simonyan.2019` amostra cada coordenada latente de uma distribuição normal padrão truncada em $[-\tau, \tau]$.
    1. Para um vetor latente 100D e $\tau \in \{0.5, 1, 2\}$, calcule a norma quadrática esperada $\mathbb{E}[\|z\|^2]$ sob amostragem truncada e compare-a com $\mathbb{E}[\|z\|^2] = 100$ durante o treinamento.
    1. Avalie `ema_G` sob amostragem truncada para $\tau \in \{0.5, 1, 2, \infty\}$ e relate o alinhamento de classe, a precisão e a revocação por classe e a FD contra `f_real`. Verifique que diminuir $\tau$ troca revocação por maior alinhamento e precisão, aproximando o gerador do regime de protótipos próximos ao centroide.

   *Adaptado de Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Problema 15.6.*
   :exlabel:`ex_conditional-biggan-s-truncation-trick`

<!--en:42930edb-->
1. **Viés da GAN com classificador auxiliar (AC-GAN).** ● Uma AC-GAN :cite:`Odena.Olah.Shlens.2017` treina um classificador auxiliar $C(c \mid x)$ e adiciona a entropia cruzada $-\mathbb{E}_{c \sim p(c), x \sim q(\cdot \mid c)}[\log C(c \mid x)]$ à perda do gerador.
    1. Mostre que essa perda auxiliar do gerador é igual a

       $$\mathbb{E}_{x \sim q}\Big[H\big(q(\cdot \mid x)\big) + D_{\textrm{KL}}\big(q(\cdot \mid x) \,\|\, C(\cdot \mid x)\big)\Big].$$

    1. Quando $C(c \mid x) = p(c \mid x)$ e as classes se sobrepõem ($H(p(\cdot \mid x)) > 0$), explique por que minimizar esse termo incentiva o gerador a evitar regiões de sobreposição da distribuição de dados, reduzindo a diversidade intraclasse em comparação com o discriminador de projeção (:eqref:`eq_gan_cond_bayes`).
   :exlabel:`ex_conditional-auxiliary-classifier-bias`

<!--en:042792e0-->
[Discussões](https://d2l.discourse.group/t/36813)

<!--en:909a12ea-->
Geração Condicional e Discriminadores de Projeção<br>**jogo minimax condicional · divergência JS por fatia · modulação de características · cabeça de projeção de Miyato–Koyama · avaliação de alinhamento vs. diversidade**

<!--en:fb5c23a8-->
::: {.slide title="Por Que GANs Incondicionais Não Obedecem a Pedidos de Classe"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:bfaa8ce0-->
Geradores incondicionais sorteiam amostras aleatórias da distribuição marginal de imagens $p(x)$ sem nenhum mecanismo para solicitar uma classe específica $c$ (p. ex., *“pássaro”* ou *“navio”*), legenda textual ou imagem de origem:

<!--en:6bf88dcc-->
- **Correspondência marginal $\neq$ alinhamento condicional:** suponha que um gerador de 10 classes no CIFAR-10 produza imagens realistas, mas desloque cada rótulo ciclicamente: $q(x \mid c) = p(x \mid c + 1 \bmod 10)$.

<!--en:3611b1b4-->
- Como todas as $10$ classes têm probabilidade a priori igual $p(c) = \frac{1}{10}$, sua distribuição marginal $q(x) = \sum_c p(c)q(x \mid c) = p(x)$ reproduz os dados **perfeitamente** ($\mathrm{JS}(p(x), q(x)) = 0$), embora todo pedido de classe retorne o objeto errado.

<!--en:2cd9bbb1-->
- **Solução (Mirza e Osindero, 2014):** fornecer a condição $c$ **tanto** ao gerador $G(z, c)$ quanto ao discriminador $D(x, c)$.

<!--en:bd9fbf4b-->
::: {.slide title="O Jogo Minimax Condicional em Pares (x, c)"}

<!--en:9d5e7bff-->
[Formulação e Crítico Ótimo]{.kicker}

<!--en:5bccc0d5-->
- **Pares conjuntos reais vs. gerados:** comparam-se pares reais $(x, c) \sim p(x, c)$ com pares gerados nos quais $c \sim p(c)$ é sorteado da marginal real e $x' = G(z, c) \sim q(\cdot \mid c)$.

<!--en:403e39c7-->
- **Cancelamento da distribuição a priori compartilhada $p(c)$:** a otimização pontual em $\mathcal{X} \times \mathcal{C}$ cancela $p(c)$ no numerador e no denominador, recuperando exatamente o logaritmo da razão de densidades por fatia.

<!--en:2e5f5ca0-->
::: {.slide title="Divergência JS Condicional Esperada e Classes Raras"}

<!--en:78372514-->
[Valor Populacional e Desbalanceamento de Classes]{.kicker}

<!--en:f6117c1e-->
- **Jogo independente por fatia de condição $c$:** atinge o mínimo global $-2\log 2$ se e somente se $q(\cdot \mid c) = p(\cdot \mid c)$ para todo $c$ com $p(c) > 0$ (detectando deslocamentos cíclicos de rótulos imediatamente).

<!--en:31399d60-->
- **Armadilha das classes raras:** como a fatia $c$ é ponderada por $p(c)$, uma classe rara com $p(c) = 10^{-3}$ contribui com no máximo $0.0014$ nats — o que motiva a amostragem de minilotes balanceada por classe.

<!--en:85134e03-->
::: {.slide title="Três Mecanismos Arquiteturais de Condicionamento"}

<!--en:cbef823d-->
[Condicionamento do Gerador e do Crítico]{.kicker}

<!--en:7a360cf7-->
1. **Concatenação (Mirza e Osindero, 2014):** incorporar $c \mapsto e_c$ e concatenar com o vetor latente $z$ ou expandir por broadcast sobre mapas espaciais de características (p. ex., $4 \times 4 \times d_e$).

<!--en:102e4b8e-->
2. **Modulação de características (BatchNorm Condicional / AdaIN / FiLM):** aplicar escala e deslocamento por canal dependentes da condição, $a(c) \odot h + b(c)$, após convoluções ao longo do gerador.

<!--en:d6aed7b0-->
3. **Cabeça discriminadora de projeção (Miyato e Koyama, 2018):** calcular o produto interno $e_c^\top \phi(x) + \psi_0(x)$ entre um embedding de classe $e_c$ e o vetor de características agregadas $\phi(x)$ do crítico.

<!--en:f3f7d2da-->
::: {.slide title="Camada de Modulação de Características por Canal"}

<!--en:c3a5cd44-->
[Inicialização Identidade e Gradientes Esparsos]{.kicker}

<!--en:9f6973f1-->
`Modulate` armazena tabelas de embeddings de escala $a(c)$ e deslocamento $b(c)$ por classe inicializadas na transformação identidade $a(c) = \mathbf{1}, b(c) = \mathbf{0}$. Como uma consulta de embedding retropropaga gradientes apenas para as linhas lidas no minilote, um passo na classe $3$ atualiza apenas a linha $3$:

<!--en:d2f8e103-->
::: {.slide title="Deduzindo a Cabeça de Projeção via Regra de Bayes"}

<!--en:ce3837d9-->
[Decomposição de Miyato e Koyama]{.kicker}

<!--en:9f4a3cb5-->
- **Decomposição aditiva:** a regra de Bayes divide o logaritmo da razão condicional em **alinhamento de classe** $\log(p(c \mid x)/q(c \mid x))$ mais **realismo incondicional** $\log(p(x)/q(x))$.

<!--en:4ea7dc66-->
- **Cabeça de produto interno (Miyato e Koyama, 2018):** modelar $p(c \mid x)$ e $q(c \mid x)$ como classificadores softmax sobre as características $\phi(x)$ do crítico torna o logaritmo da razão linear em $\phi(x)$ com embedding de classe $e_c = u_c - w_c$.

<!--en:0d6fb44b-->
::: {.slide title="Discriminador de Projeção vs. Classificador Auxiliar"}

<!--en:18c987fe-->
[Por Que Não Forçar Entropia Baixa de Classe?]{.kicker}

<!--en:a9c3c324-->
- **Viés de redução de entropia da AC-GAN (Odena et al., 2017):** minimizar $H(q(\cdot \mid x'))$ penaliza o gerador por posicionar amostras onde as classes verdadeiras se sobrepõem ($H(p(\cdot \mid x)) > 0$), colapsando a diversidade intraclasse em direção a protótipos canônicos exagerados.

<!--en:1e6c7fcd-->
- **Crítico de projeção não viesado:** estima $\log(p(c \mid x)/q(c \mid x))$, que se anula em $q(\cdot \mid c) = p(\cdot \mid c)$ sem forçar a entropia condicional a zero.

<!--en:3c373d43-->
::: {.slide title="Implementando CondGenerator e ProjectionCritic"}

<!--en:2dc21d1a-->
[Backbone CIFAR-10 32×32]{.kicker}

<!--en:79229161-->
::: {.slide title="Implementando CondGenerator e ProjectionCritic (cont.)"}

<!--en:2dc21d1a-2-->
[Backbone CIFAR-10 32×32]{.kicker}

<!--en:0ddda4d5-->
Verificação de formas: o gerador mapeia latentes de 100 dimensões e rótulos em imagens RGB $32 \times 32$, e o crítico retorna uma pontuação por imagem:

<!--en:085ecbfa-->
::: {.slide title="Pareamento Relativístico da Mesma Classe no CIFAR-10"}

<!--en:0dd06fbe-->
[Protocolo de Treinamento e Invariância a Deslocamento]{.kicker}

<!--en:bc23c4d9-->
Treinam-se `CondGenerator` e `ProjectionCritic` em $50{,}000$ imagens do CIFAR-10 ($32 \times 32$) por $15{,}000$ passos via `train_r3gan` (tamanho de lote $128$, $\gamma = 0.5$), pareando cada imagem real com uma imagem gerada da **mesma classe $c$**:

<!--en:2d66ed17-->
- **Perda de pareamento da mesma classe:** $-\mathbb{E}_{c}[\log \sigma(D(x, c) - D(x', c))]$ estabiliza-se perto de $0.52$ (abaixo de $\log 2 \approx 0.69$), com a acurácia de ranqueamento da mesma classe fora da amostra estabilizando-se em torno de $0.80$.

<!--en:a8e9e47a-->
- **Invariância a deslocamento por classe:** como as comparações ocorrem apenas dentro de cada classe $c$, deslocar $D(x, c) \mapsto D(x, c) + \zeta_c$ por uma constante arbitrária $\zeta_c$ dependente da classe mantém a perda de pareamento inalterada.

<!--en:8ac61b3d-->
::: {.slide title="Amostras do CIFAR-10 Condicionadas por Classe"}

<!--en:251414b2-->
[Visualizando as 10 Classes Solicitadas]{.kicker}

<!--en:f92e0b4b-->
Gerando $9$ sorteios latentes aleatórios para cada uma das $10$ classes solicitadas do CIFAR-10 a partir do gerador EMA `ema_G`:

<!--en:e5968fe0-->
::: {.slide title="Três Eixos Ortogonais de Falha na Avaliação"}

<!--en:f7ca5205-->
[Taxonomia de Avaliação]{.kicker}

<!--en:fa42de42-->
- **Eixo 1: classe errada ($q(\cdot \mid c) = p(\cdot \mid c')$):** detectada imediatamente por um **classificador árbitro** independente, enquanto a FD marginal e o $\mathrm{MMD}^2$ ficam completamente cegos se a mistura marginal coincidir.

<!--en:b32225f8-->
- **Eixo 2: baixa fidelidade das amostras (borrões/artefatos):** detectada pela **FD marginal** e pela **precisão $K$-NN por classe**.

<!--en:8e3ffc59-->
- **Eixo 3: baixa diversidade intraclasse (colapso em protótipos):** a acurácia do árbitro e a precisão na verdade *recompensam* protótipos canônicos; a **revocação $K$-NN por classe** é necessária para capturar perda de modas dentro da classe $c$.

<!--en:69c92dd6-->
::: {.slide title="Medindo o Alinhamento de Classe com uma CNN Árbitra" layout="tall-output"}

<!--en:5c465d26-->
[Eixo 1: Alinhamento com a Condição]{.kicker}

<!--en:fcb77a4b-->
Treina-se o classificador de 3 blocos no CIFAR-10 `FeatureCNN` (com espelhamentos horizontais e deslocamentos de 4 pixels) por $15$ épocas como árbitro independente ($78\%$ de acurácia de teste) e avalia-se sua acurácia em $500$ imagens geradas por classe:

<!--en:a484acf4-->
- **Forte proximidade com fotografias reais:** o alinhamento médio de classe nas $10$ classes é **$0.72\text{--}0.74$**, apenas $4\text{--}6$ pontos percentuais abaixo da acurácia do árbitro nas imagens reais de teste do CIFAR-10 ($0.78$).

<!--en:1c353cef-->
- Tanto nas imagens reais quanto nas geradas, *gato* ($0.51\text{--}0.58$) é a classe mais difícil e *automóvel/navio/caminhão* ($\ge 0.79$) são as mais fáceis.

<!--en:c71b18e0-->
::: {.slide title="Distâncias Marginais de Características vs. Piso Real de Teste"}

<!--en:c9b0e3eb-->
[Eixo 2: Correspondência da Distribuição Marginal]{.kicker}

<!--en:9614ffd7-->
Dividir as $10{,}000$ imagens de teste do CIFAR-10 em um conjunto de referência de $5{,}000$ imagens (`f_real`, $500$ por classe) e um piso real de $5{,}000$ imagens (`f_real2`, $500$ por classe) serve de referência para as $5{,}000$ imagens geradas no espaço de características 128D do árbitro:

<!--en:1742ec37-->
- O conjunto gerado obtém $\mathrm{FD} \approx 1.6\text{--}2.0$ ($10\text{--}12\times$ o piso real de amostra finita de $\approx 0.15$) e $\mathrm{MMD}^2 \approx 0.11$, com um segundo sorteio latente alterando a FD em $< 0.1$. Menos de $1\%$ das saídas brutas do gerador caem fora de $[-1, 1]$ antes do truncamento.

<!--en:4d55e56d-->
::: {.slide title="Precisão e Revocação por Classe no CIFAR-10"}

<!--en:b25ff3f4-->
[Eixo 3: Cobertura Intraclasse]{.kicker}

<!--en:c2033cd1-->
Calcular a precisão e a revocação 3-NN **separadamente dentro de cada classe $c$** contra as $500$ imagens de teste de referência da classe $c$ separa o realismo das amostras da diversidade intraclasse:

<!--en:934b30f2-->
- **Precisão superior à do piso real ($0.90$ vs. $0.85$):** as características geradas ficam bem dentro do núcleo de alta densidade de cada agrupamento real de classe.

<!--en:c4c4d1ad-->
- **Menor revocação ($0.58$ vs. $0.83$) e variância intraclasse $20\%$ menor:** cerca de $42\%$ das imagens reais de teste não têm vizinho gerado dentro de sua bola 3-NN — mostrando que o gerador se concentra perto de modas canônicas de classe em vez de cobrir toda a diversidade de cada classe.

<!--en:7edc716d-->
::: {.slide title="A Armadilha dos Protótipos: O Alinhamento Recompensa o Colapso"}

<!--en:5c23d9ff-->
[Baseline de Protótipos Próximos ao Centroide]{.kicker}

<!--en:43892040-->
Para provar que alto alinhamento no classificador e alta precisão podem mascarar um colapso de diversidade, constrói-se um **baseline de protótipos** selecionando as $100$ imagens do piso real por classe mais próximas do centroide de características de sua classe:

<!--en:11111af9-->
**O paradoxo dos protótipos:** selecionar apenas as $100$ imagens reais mais canônicas por classe eleva o **alinhamento de classe** para $\approx 0.9$ (superando imagens reais aleatórias em $\approx 0.8$) e a **precisão** para $\approx 0.97$, ao mesmo tempo em que colapsa a **revocação** de $\approx 0.85 \to \approx 0.37$ e piora a **FD** em sete vezes ($0.43 \to \approx 3$). O *truque de truncamento* da BigGAN explora deliberadamente essa contrapartida truncando $z \in [-\tau, \tau]$.

<!--en:ad79f5b3-->
::: {.slide title="Teste de Conceitos: Críticos Condicionais e Métricas"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:3d0bf752-->
Teste seu entendimento sobre arquiteturas e avaliação de GANs condicionais:

<!--en:31ef847f-->
1. **Comparando pontuações do crítico entre classes:** após o treinamento RpGAN com pares da mesma classe no CIFAR-10, seu crítico de projeção tem pontuação média $+4.2$ em gatos reais e $-1.5$ em caminhões reais. Isso significa que o crítico considera gatos mais realistas do que caminhões?

<!--en:4d23db7f-->
2. **Efeito do truncamento latente ($\tau \downarrow$):** o truque de truncamento da BigGAN amostra cada coordenada latente de uma normal padrão truncada em $[-\tau, \tau]$. À medida que $\tau$ diminui de $\infty$ em direção a $0.5$, em que sentido se movem o alinhamento de classe, a precisão por classe, a revocação por classe e a FD?

<!--en:557b98b6-->
**Respostas:**

<!--en:bb8aa35a-->
1. **Não.** Como o pareamento da mesma classe avalia apenas diferenças $D(x, c) - D(x', c)$ dentro da mesma classe $c$, somar um deslocamento arbitrário por classe $\zeta_c$ mantém o objetivo inalterado. Pontuações entre classes diferentes não estão em uma escala compartilhada.

<!--en:60d05002-->
2. Truncar $z$ puxa as amostras geradas para perto do centroide de alta densidade de cada classe, imitando o **baseline de protótipos mais próximos do centroide**: **o alinhamento de classe e a precisão aumentam**, enquanto **a revocação por classe cai** e **a FD piora (aumenta)**.

<!--en:11d1870d-->
::: {.slide title="Teste de Conceitos: Críticos Condicionais e Métricas (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:48824d90-->
3. **Usando o crítico como classificador pós-treinamento:** por que um crítico condicional ótimo corrigido por deslocamento $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ deve cair para a acurácia de classificação de palpite aleatório ($1/10$) à medida que o gerador converge ($q(\cdot \mid c) \to p(\cdot \mid c)$)?

<!--en:23db34b8-->
**Resposta:**

<!--en:4e490368-->
3. Pela regra de Bayes, $D^\star(x, c) - D^\star(x, c')$ $= \log \frac{p(c \mid x)}{p(c' \mid x)} - \log \frac{q(c \mid x)}{q(c' \mid x)}$. À medida que $q(\cdot \mid c) \to p(\cdot \mid c)$, a distribuição a posteriori gerada iguala a verdadeira e $D^\star(x, c) \to 0$ para toda classe $c$.

<!--en:1c6494ff-->
::: {.slide title="Resumo: GANs Condicionais e Avaliação"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:5f6d474b-->
| Componente / métrica | Forma matemática | Invariante principal ou ponto cego | Papel prático em GANs condicionais |

<!--en:ee7b7bc0-->
| **Jogo condicional de perda logarítmica** | $\max_D V = \mathbb{E}_c[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$ | Crítico ótimo $D^\star(x, c) = \log \frac{p(x \mid c)}{q(x \mid c)}$ | Iguala toda fatia condicional $q(\cdot \mid c) = p(\cdot \mid c)$ |

<!--en:3c33657f-->
| **Camada de modulação de características** | $\mathrm{Modulate}(h, c) = a(c) \odot h + b(c)$ | Inicialização $a = \mathbf{1}, b = \mathbf{0}$ (identidade); gradientes esparsos por linha | Injeta classe/legenda/passo de tempo em cada bloco do gerador |

<!--en:807e8f79-->
| **Cabeça crítica de projeção** | $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$, $\;e_c = u_c - w_c$ | Deduzida de $\log\frac{p(c \mid x)}{q(c \mid x)} + \log\frac{p(x)}{q(x)}$ | Crítico condicional não viesado (evita o viés de entropia da AC-GAN) |

<!--en:f0a4cc2e-->
| **Pareamento RpGAN da mesma classe** | $-\mathbb{E}_c[\log\sigma(D(x, c) - D(x', c))]$ | Invariante a deslocamentos por classe $D(x, c) + \zeta_c$ | Monitorar acurácia de pares intraclasse fora da amostra $\hat{P}(D(x,c) > D(x',c))$ |

<!--en:de48a264-->
| **Alinhamento do árbitro e precisão** | $\hat{P}(\text{referee}(G(z, c)) = c)$ e cobertura de bolas reais 3-NN | Cegos ao colapso intraclasse (recompensam protótipos) | Medem obediência à classe e realismo por amostra |

<!--en:8f74ecf3-->
| **Revocação 3-NN por classe e FD** | Fração do conjunto de teste real da classe $c$ em bolas geradas | Sensíveis ao tamanho amostral $n$ | Detectam perda de modas intraclasse e colapso em protótipos |

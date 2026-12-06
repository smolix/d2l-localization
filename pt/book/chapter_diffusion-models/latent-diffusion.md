<!--en:15ae8a37-->
# Difusão Latente e Transformers

<!--en:d62ada5c-->
Executar um modelo de difusão diretamente no espaço de pixels avalia a rede de remoção de ruído em todos os pixels a cada passo de amostragem. Enquanto imagens $28 \times 28$ em tons de cinza contêm apenas $784$ valores, uma fotografia RGB $512 \times 512$ contém $786{,}432$ e, como mostrou a :numref:`subsec_diffusion-design-space-scales`, a maioria dessas dimensões de alta frequência carrega apenas textura fina imperceptível. A *difusão latente* :cite:`Rombach.Blattmann.Lorenz.ea.2022` separa compressão perceptual de geração semântica: um autoencoder variacional primeiro comprime cada imagem em uma grade espacial de menor dimensão de *latentes*, e o modelo de difusão treina e amostra nesse espaço latente por uma fração dos FLOPs por passo, executando o decodificador apenas uma vez por amostra gerada.

<!--en:7c154fd2-->
Uma segunda mudança arquitetural substitui a U-Net convolucional por um *transformer de difusão* (DiT) :cite:`Peebles.Xie.2023` que processa a imagem ou grade latente como uma sequência de tokens de patches modulados por normalização de camada adaptativa (`adaLN-Zero`). Nesta seção treinamos um autoencoder convolucional regularizado por KL no Fashion-MNIST, executamos flow matching de velocidade em seus latentes $7 \times 7 \times 4$, diagnosticamos a contrapartida entre distorção do decodificador e modelabilidade latente :cite:`Dieleman.2025` e comparamos backbones U-Net e DiT em diferentes escalas computacionais.

<!--en:6a9d3aa9-->
## Compressão Perceptual

<!--en:f46e8f27-->
### O Custo dos Pixels

<!--en:90d14b59-->
Cada passo de amostragem avalia a rede sobre a imagem inteira. Uma convolução aplica seu kernel em cada pixel, de modo que o custo de uma U-Net cresce com o número de pixels; a atenção compara cada posição com todas as outras, de modo que seu custo cresce com o quadrado delas. Uma imagem colorida $512 \times 512$ contém $512 \cdot 512 \cdot 3 = 786{,}432$ números, e um amostrador de cinquenta passos toca cada um deles cinquenta vezes. A maior parte desses números descreve detalhes. Escreva uma imagem em uma base de Fourier: o número de frequências até $k$ ciclos por imagem cresce como $k^2$, de modo que a maioria das coordenadas pertence a frequências finas e, na :numref:`subsec_diffusion-design-space-scales`, a potência das imagens do Fashion-MNIST caía três ordens de grandeza de um para quatorze ciclos por imagem. As inúmeras coordenadas finas carregam pouca potência da imagem.

<!--en:eab3eae3-->
A teoria de taxa–distorção fornece o vocabulário para decidir o que descartar: para cada nível de distorção, a função taxa–distorção indica o menor número de bits por imagem de que um código precisa (:numref:`subsec_mdl-rate-distortion`). Quais bits fazem falta a um observador humano é uma questão sobre percepção humana, não sobre erro quadrático, e :citet:`Rombach.Blattmann.Lorenz.ea.2022` responderam a ela por observação: um modelo de verossimilhança de imagens naturais gasta a maior parte de seus bits na extremidade de baixa distorção da curva, em detalhes que ninguém percebe. Eles delegam essa *compressão perceptual* a um autoencoder e a *compressão semântica*, a modelagem do que a imagem mostra, ao modelo de difusão. O autoencoder do Stable Diffusion mapeia uma imagem $512 \times 512 \times 3$ em um latente $64 \times 64 \times 4$, 48 vezes menos números. Cada passo de difusão opera sobre o latente, e o decodificador executa uma única vez por amostra.

<!--en:147e8a54-->
O que torna um latente bom? Ele precisa reter informação suficiente para que o decodificador restaure a imagem e, ao mesmo tempo, ser fácil para o modelo de difusão aprender — duas exigências em tensão: um latente que guardasse cada pixel reconstruiria perfeitamente e seria tão difícil de modelar quanto os próprios pixels. :citet:`Dieleman.2025` dá nome às três grandezas dessa relação. A *taxa* é quantos números o latente possui, a *distorção* é quanto o decodificador perde e a *modelabilidade* é quão bem se sai um modelo generativo dos latentes. Nosso autoencoder mapeia 784 números em uma grade $7 \times 7$ com quatro canais, uma taxa de 196 números (:numref:`fig_diffusion-latent-pipeline`).

<!--en:77f4f66a-->
![Difusão latente. O codificador mapeia uma imagem em um latente menor, o modelo de difusão treina e amostra em latentes, e o decodificador mapeia um latente amostrado de volta em uma imagem. Acima: nosso autoencoder, de $28 \times 28 \times 1$ (784 números) para $7 \times 7 \times 4$ (196). Abaixo: o do Stable Diffusion, de $512 \times 512 \times 3$ (786 432) para $64 \times 64 \times 4$ (16 384).](../img/mdl-diffusion-latent-pipeline.svg)

<!--en:add4c25c-->
### O Autoencoder

<!--en:e8fc9287-->
A modelabilidade é a menos óbvia das três grandezas, então especifiquemos o que um modelo de difusão exige de um latente. Ele precisa de uma escala conhecida, contra a qual o ruído do caminho gaussiano é calibrado; ausência de valores discrepantes isolados; e latentes próximos que decodifiquem em imagens semelhantes, para que um latente ligeiramente impreciso ainda gere uma imagem plausível. Um autoencoder treinado apenas para reconstruir não garante nada disso. Nada o impede de armazenar seus códigos em uma escala na casa dos milhares ou de decodificar dois códigos vizinhos em um sapato e uma camisa.

<!--en:d40c20e7-->
O autoencoder variacional :cite:`Kingma.Welling.2014` oferece um remédio para as três exigências. O codificador produz uma média $\boldsymbol\mu$ e um desvio padrão $\mathbf{s}$ para cada um dos 196 números latentes, o latente é sorteado como $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$ com $\boldsymbol\xi$ normal padrão, e o decodificador mapeia $\mathbf{z}$ em uma reconstrução $\hat{\mathbf{x}}$. A perda soma ao erro de reconstrução um termo que puxa cada número latente em direção a uma normal padrão:

<!--en:b35f2e80-->
A soma corresponde à divergência de Kullback–Leibler $D_{\mathrm{KL}}\big(\mathcal{N}(\boldsymbol\mu, \mathrm{diag}(\mathbf{s}^2))
\,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\big)$, o termo do limite inferior da evidência (:numref:`sec_mdl-latent-em-elbo`), e $\beta$ é seu peso (não o $\beta_k$ do cronograma). Lida à luz das três exigências, a perda cumpre dois papéis. Puxar cada $\mu_j$ para zero e cada $s_j$ para um fixa a escala e penaliza valores extremos. Sortear $\mathbf{z}$ com ruído de amplitude $\mathbf{s}$ durante o treinamento apresenta ao decodificador códigos que oscilam em cerca de $\mathbf{s}$, ensinando-o a decodificá-los de maneira parecida, o que atende à terceira exigência.

<!--en:e4dd6f0c-->
A intensidade desse efeito depende de $\beta$. Com $\beta = 10^{-4}$, nossa escolha, a reconstrução continua no comando. Nesse peso, o termo KL fixa a escala e impede que o ruído do codificador colapse para zero, mas é fraco demais para fazer latentes vizinhos decodificarem de forma semelhante. Se isso importa ou não na prática não é óbvio, e vamos medi-lo abaixo.

<!--en:64af9974-->
Os autoencoders de grandes sistemas acrescentam outros ingredientes. Em geral, são treinados com um crítico que avalia patches de imagem e com uma perda perceptual, pois o erro quadrático suaviza texturas plausíveis em um borrão (:numref:`sec_gan_beyond`); um grande autoencoder recente, o ViTok-v2, dispensou o crítico em favor de uma perda perceptual fixa ao escalar :cite:`Hansen-Estruch.Chen.Ramanujan.ea.2026`. O nosso não precisa de nenhum dos dois, já que preserva um quarto dos números de uma pequena imagem em tons de cinza sobre fundo preto, enquanto o do Stable Diffusion preserva um quadragésimo oitavo de uma fotografia. Outros autoencoders quantizam o latente em tokens discretos :cite:`Esser.Rombach.Ommer.2021,Chang.Zhang.Jiang.ea.2022`, produzindo um código limitado sem escala para calibrar e exatamente o tipo de entrada sobre o qual opera a difusão mascarada (:numref:`sec_diffusion-discrete`).

<!--en:e00a796f-->
Nosso autoencoder empilha os blocos residuais da U-Net, sem embedding, nas larguras 64 e 128; seu codificador reduz a resolução pela metade duas vezes até uma grade $7 \times 7$ com uma média e uma log-variância por canal latente, e seu decodificador espelha essa estrutura.

<!--en:2e80b005-->
Treinamo-lo por 20 000 atualizações com `d2l.train_regression` da :numref:`sec_diffusion-denoising`, que executa o Adam sobre uma perda e retorna o modelo treinado, uma média móvel de seus pesos e as perdas. A taxa de aprendizado decai até zero seguindo um cosseno, de modo que os pesos finais dispensam média móvel. Uma observação sobre o custo antes de começar: esta seção treina dois autoencoders e quatorze modelos de difusão por 20 000 atualizações cada e, em uma única RTX 4090, o notebook inteiro leva cerca de uma hora e meia — muito mais em uma CPU.

<!--en:1cc1ca62-->
A primeira linha exibe oito imagens de teste; a segunda, a saída do decodificador para suas médias latentes.

<!--en:97f0e3e5-->
As reconstruções são difíceis de distinguir dos originais. Para medi-las, usamos a distância de Fréchet (FD) da :numref:`sec_diffusion-images`, a distância entre gaussianas ajustadas às características que um pequeno classificador, `d2l.FeatureCNN`, extrai de dois conjuntos de imagens. Dois conjuntos de imagens reais também diferem por acaso, por isso imprimimos a FD entre dois conjuntos disjuntos de 5000 imagens de teste como o *piso*. Todas as FDs nesta seção usam 5000 imagens; com 1000, o piso é cerca de cinco vezes maior (:numref:`subsec_diffusion-fd-reference`).

<!--en:1e0ba686-->
Usando `fd`, codificamos e decodificamos agora as 5000 imagens de teste restantes `X_test[5000:]` em lotes para medir tanto o erro quadrático de reconstrução por pixel quanto a distância de Fréchet de reconstrução `fd_rec`:

<!--en:03882441-->
As reconstruções obtêm uma FD de 0.6 a 0.8 contra o piso de 0.17, com um erro quadrático de cerca de 0.004 por pixel. Essa é a distorção do autoencoder, e também a pontuação de um modelo latente perfeito: se o modelo de difusão gerasse latentes exatamente como o codificador os produz, o decodificador os transformaria em reconstruções, a menos do pequeno ruído do codificador. Todo modelo latente abaixo é interpretado em comparação com esse número. Trata-se de uma referência, e não de um limite inferior, por um motivo que o teste de perturbação abaixo revelará.

<!--en:960b0453-->
Codificamos o conjunto de treinamento uma única vez e imprimimos o desvio padrão dos latentes, a média de $\mathbf{s}$ do codificador e o excesso de curtose de todos os valores latentes, que é zero para uma distribuição normal e elevado quando poucos valores ficam muito distantes.

<!--en:d619b862-->
Os latentes têm desvio padrão ligeiramente abaixo de um, por isso os multiplicamos por um fator $c$ de cerca de 1.05, ajustando-os à variância unitária do ruído do caminho, e o excesso de curtose fica próximo de zero ou negativo: não há caudas pesadas. Duas das três exigências estão atendidas. O desvio padrão do codificador é de 0.02 a 0.03, de modo que durante o treinamento o decodificador viu cada código borrado em cerca de 3 por cento da dispersão dos latentes, e quase nunca em mais de um décimo. A terceira exigência — que latentes ligeiramente imprecisos decodifiquem em imagens plausíveis — é aquela que esse termo KL fraco não supre.

<!--en:8aa0cf44-->
## Difusão no Espaço Latente

<!--en:5c74e200-->
### A Mesma Regressão em Latentes

<!--en:a0951d82-->
Com o autoencoder fixado, nada muda além dos dados, e aí está o atrativo do esquema: tudo o que as seções anteriores construíram continua valendo. Cada lote sorteia os latentes de 128 imagens de treinamento, $\mathbf{z}_0 =
c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi)$, diretamente da distribuição do codificador, como fazem :citet:`Rombach.Blattmann.Lorenz.ea.2022`. Treinamos no caminho linear da :numref:`sec_diffusion-gaussian-paths`: formamos $\mathbf{z}_t = (1 - t)\,\mathbf{z}_0 + t\,\boldsymbol\epsilon$ e fazemos a regressão da saída da rede sobre a velocidade $\boldsymbol\epsilon - \mathbf{z}_0$.

<!--en:b9148a39-->
O fator de escala importa porque o caminho mistura os dados com ruído de variância unitária. Latentes com desvio padrão igual a cinco deslocariam a log-SNR em todos os instantes por $\log 25$ (Exercício :exref:`ex_latent-scale-factor`), e é por essa razão que o Stable Diffusion multiplica seus latentes por 0.18215. A rede é a U-Net da :numref:`sec_diffusion-images` com quatro canais de entrada e de saída, e uma única `loss_fn` atende tanto imagens quanto latentes.

<!--en:72605a81-->
Como referência, treinamos a mesma U-Net sobre pixels. Ambas as execuções realizam 20 000 atualizações, o dobro do orçamento da :numref:`sec_diffusion-samplers`, pois os transformers abaixo precisam de treinamentos mais longos e esse modelo em pixels serve de referência para eles também.

<!--en:cda5c60c-->
`sample` gera 5000 amostras a partir de ruído fixo com 50 passos de Euler de `d2l.ode_sample` (:numref:`sec_diffusion-integration`), e `decode` desfaz o fator de escala e decodifica os latentes. A primeira linha abaixo exibe amostras do modelo em pixels; a segunda, amostras decodificadas do modelo latente.

<!--en:ad554a23-->
Ambas as linhas exibem peças reconhecíveis. O modelo latente atinge uma FD em torno de 2 (de 2.0 a 2.2), e o modelo em pixels, cerca de 1.5. Ambos são incondicionais, assim como todos os modelos desta seção, de modo que nenhum deles pode ser comparado ao valor condicional por classe de 0.8 da :numref:`sec_diffusion-images`.

<!--en:f3f6c787-->
Quanto o modelo latente economizou? `train_step_gflops` conta as operações em ponto flutuante de um passo de treinamento, em passagem direta e passagem reversa sobre 128 entradas, em bilhões (GFLOP).

<!--en:139c4f5e-->
Avaliar `train_step_gflops` na U-Net latente de quatro canais (`latent_shape`) e na U-Net em pixels de canal único (`image_shape`) compara diretamente o custo aritmético por passo de cada uma:

<!--en:5aa239c7-->
A U-Net latente exige cerca de uma dúzia de GFLOP por passo, e a U-Net em pixels, cerca de

<!--en:b90c7543-->
200. Cada avaliação da rede latente, no treinamento e em cada passo de amostragem, custa menos de um décimo da aritmética.

<!--en:b4719f82-->
### Tolerância do Decodificador e Erro do Modelo

<!--en:b66ef335-->
Assim, o modelo latente é muito mais barato e um pouco pior: sua FD é cerca de 1.4 vez a do modelo em pixels e cerca de três vezes a das reconstruções. Nos termos de Dieleman, uma taxa de 196 números veio acompanhada de uma distorção de 0.6 a 0.8, e a distância daí até as amostras mede a modelabilidade. De onde vem essa lacuna? Duas causas se apresentam. O modelo latente pode estar gerando latentes diferentes dos do codificador, o que é um erro próprio dele. Ou pode estar gerando latentes apenas levemente deslocados, que um decodificador treinado em códigos perturbados em cerca de 3 por cento da dispersão transforme em imagens ruins. O termo KL fraco torna plausível a segunda causa.

<!--en:aa30e078-->
Para distinguir entre as duas, construímos um decodificador que tolere códigos imprecisos, verificamos que ele de fato os tolera e depois treinamos modelos latentes em seus latentes. Se a intolerância causar a lacuna, as amostras deles deverão aproximar-se das reconstruções. O candidato é um segundo autoencoder, treinado com peso KL dez vezes maior. O teste decodifica latentes propositalmente perturbados: as médias latentes das outras 5000 imagens de teste somadas a ruído gaussiano de $\sigma$ vezes o desvio padrão dos latentes. Façamos antes uma previsão: o segundo codificador deve borrar mais seus códigos, de modo que seu decodificador deve tolerar erros maiores e reconstruir pior.

<!--en:b2f1ae2c-->
`perturbed_decodes` imprime o desvio padrão do codificador em unidades do desvio padrão dos latentes, o erro de reconstrução e a FD, e, para cada $\sigma$, a variação quadrática média da imagem decodificada e sua FD.

<!--en:41722e85-->
Ambas as previsões se confirmam. O peso dez vezes maior faz o codificador borrar cada código em cerca de um quinto da dispersão dos latentes, sete vezes mais que antes, e suas reconstruções pontuam cerca de 0.3 pior. Com metade da dispersão, a FD do decodificador fraco salta acima de 3, enquanto a do tolerante permanece perto de 1.3. Ainda assim, as imagens decodificadas mudam quase na mesma proporção em ambos, de 0.053 a 0.055 por pixel contra 0.061 a 0.062. O termo KL mais forte não ensinou o decodificador a ignorar um código errado; ensinou-o a decodificar um código errado em uma peça diferente, porém plausível, que é exatamente o que uma distância de Fréchet recompensa.

<!--en:9578d355-->
Os resultados impressos trazem também uma pequena surpresa. Para ambos os autoencoders, um pouco de ruído reduz a FD abaixo da FD das próprias reconstruções (em $\sigma = 0.1$ para ambos, e ainda mais em $\sigma = 0.3$ para o tolerante), embora as imagens decodificadas se afastem das originais. Uma explicação provável é que decodificar a média de cada código produz uma imagem ligeiramente suave demais, uma média sobre os códigos que o decodificador viu no treinamento, e que um pouco de ruído restaura parte da variedade das imagens reais; nenhuma célula aqui testa essa hipótese. De todo modo, os números impressos esclarecem o ponto essencial: a FD de reconstrução é uma referência, e não um limite inferior intransponível para qualquer modelo latente.

<!--en:bae8cb07-->
O decodificador mais tolerante produz amostras melhores? `latent_unet_fd` executa a receita acima sobre os latentes de um dado autoencoder — uma U-Net latente treinada por 20 000 atualizações e amostrada com 50 passos de Euler — e retorna a FD das amostras decodificadas. Treinamos duas por autoencoder, a partir de duas sementes.

<!--en:54d1facf-->
Não produz. Toda U-Net latente com o peso dez vezes maior pontua pior do que qualquer uma com o peso fraco, por cerca de meio ponto (de 0.4 a 0.8). Isso equivale a pelo menos duas vezes e meia a variação entre as duas sementes de cada um, e as amostras do autoencoder com peso dez vezes maior também ficam mais acima de suas próprias reconstruções. Se a intolerância fosse a causa, o decodificador tolerante teria reduzido a lacuna; em nenhuma execução o fez. O teste de perturbação acrescenta uma segunda pista. Um ruído de metade da dispersão dos latentes custa ao decodificador tolerante uma FD de apenas cerca de 1.3, mas os modelos latentes treinados em seus latentes marcam de 2.6 a 2.8. Portanto, seja lá o que esses modelos errem, não se trata de um pequeno erro aleatório em torno dos latentes corretos: seus erros são maiores do que isso, ou de outra natureza. Em nossa escala, a lacuna é erro do próprio modelo latente.

<!--en:91ed84dd-->
Isso não isenta o autoencoder de responsabilidade. A mesma U-Net, treinada pela mesma receita, saiu-se claramente pior nos latentes de um codificador do que nos do outro, de modo que o codificador determina quão difícil será a tarefa do modelo latente. Essa é a modelabilidade de Dieleman, uma propriedade do autoencoder que somente um modelo de difusão treinado consegue medir. O peso KL é, portanto, uma escolha efetiva, e aqui o valor pequeno é o correto: o termo KL mais forte piorou tanto as reconstruções quanto as amostras. O Exercício :exref:`ex_latent-bottleneck` explora valores ainda mais extremos desse peso nas duas direções.

<!--en:cb29a3e1-->
O que, então, torna um latente fácil de modelar? Trabalhos desde 2024 apontam menos para o peso KL do que para o que o latente representa. O REPA :cite:`Yu.Kwak.Jang.ea.2025` adiciona uma perda que alinha os estados ocultos do modelo de difusão às características de um codificador de imagens pré-treinado, como o DINOv2, fazendo o treinamento atingir uma dada qualidade amostral várias vezes mais rápido. Autoencoders de representação :cite:`Zheng.Ma.Tong.ea.2026` vão além e abandonam por completo o codificador regularizado por KL: um codificador pré-treinado congelado fornece o latente, e apenas um decodificador é treinado para invertê-lo. Um latente desse tipo possui muito mais canais do que um latente compressivo — algo que o raciocínio anterior contaria contra ele — e, ainda assim, um modelo de difusão o aprende com mais facilidade. Nesses latentes, pontos próximos representam objetos semelhantes em vez de pixels semelhantes. Ao que tudo indica, um latente organizado por significado importa mais do que um que seja apenas pequeno e suave.

<!--en:04c835a6-->
Em $28 \times 28$, a troca não é vantajosa. O modelo em pixels já é barato, o autoencoder exige seu próprio treinamento e as amostras latentes pontuam pior.

<!--en:cde99bc9-->
## O Backbone Transformer

<!--en:db77d44f-->
A U-Net incorpora as suposições de uma rede convolucional: pixels próximos importam mais, e as mesmas características podem aparecer em qualquer posição. O vision transformer da :numref:`sec_vision-transformer` assume menos hipóteses desse tipo e, em classificação de imagens, fica atrás das redes convolucionais quando treinado com poucos dados, mas as supera quando pré-treinado em grande escala. :citet:`Peebles.Xie.2023` perguntaram se o mesmo vale para a difusão.

<!--en:6a7dc2cc-->
### Patches e Tokens

<!--en:932a4099-->
O DiT lê sua entrada exatamente como o vision transformer. Ele recorta a imagem em patches $p \times p$, mapeia cada um em um vetor de largura $d$ por uma transformação linear (uma convolução com tamanho de kernel e stride iguais a $p$), soma um embedding posicional aprendido e passa os tokens por blocos transformer com pré-normalização (:numref:`sec_transformer-block`). Com $p = 4$, uma imagem $28 \times 28$ torna-se 49 tokens de 16 pixels cada; em nossos latentes com $p = 1$, cada uma das 49 posições da grade é um token de quatro números.

<!--en:7e320bf6-->
A saída difere da de um classificador. Um removedor de ruído retorna uma previsão com a mesma forma de sua entrada, por isso o DiT mapeia cada token por uma camada linear final nos valores de seu patch e remonta os patches. Cada token prevê a velocidade de seu próprio patch, informado pela atenção sobre todos os demais. Com um token por pixel, a imagem teria 16 vezes mais tokens, e a atenção custaria 256 vezes mais.

<!--en:e09b131b-->
### Normalização de Camada Adaptativa

<!--en:750ea5db-->
O transformer também precisa do instante $t$ e, eventualmente, de um rótulo. A U-Net da :numref:`sec_diffusion-images` resolveu isso somando uma projeção aprendida do tempo e do rótulo incorporados aos mapas de características de cada bloco, um deslocamento por canal. A normalização de camada adaptativa mantém o deslocamento e acrescenta uma escala e uma porta.

<!--en:fa367693-->
Uma normalização de camada padroniza cada token e aplica uma escala e um deslocamento aprendidos. Na *normalização de camada adaptativa*, a escala $\mathbf{a}$ e o deslocamento $\mathbf{b}$ são calculados a partir da condição $\mathbf{c}$, a soma de um embedding de tempo com um embedding de rótulo, e a condição também define uma *porta* $\mathbf{g}$ sobre a saída de cada subcamada. Um bloco calcula

<!--en:44a699ba-->
em que $\mathrm{LN}$ não possui escala nem deslocamento próprios, e os seis vetores provêm de uma única camada linear aplicada a $\mathrm{SiLU}(\mathbf{c})$, compartilhada por todos os tokens de uma imagem. Assim, um pequeno produto matriz–vetor por imagem amplifica ou atenua cada característica de cada subcamada, de modo distinto em cada nível de ruído.

<!--en:74ae89a3-->
A camada linear começa inicializada com zero, daí o nome *adaLN-Zero*. Todas as portas valem então zero, cada bloco calcula a identidade, e a camada final, também inicializada com zero, produz zero. O treinamento parte de uma rede que prevê velocidade nula em toda parte, e cada bloco entra em ação gradualmente à medida que suas portas crescem (:numref:`fig_diffusion-dit-block`). De tudo o que compõe o bloco, as portas inicializadas em zero são o detalhe essencial a guardar. :citet:`Peebles.Xie.2023` compararam esse projeto com anexar a condição como tokens extras, com atenção cruzada sobre ela e com normalização de camada adaptativa sem as portas, e o adaLN-Zero produziu as melhores amostras entre as quatro opções. O Exercício :exref:`ex_latent-zero-gate` mostra o efeito dessa inicialização em zero nas primeiras duas mil atualizações.

<!--en:8fce95cf-->
Um instante ou um rótulo corresponde a um único vetor por imagem, o que se ajusta bem à normalização de camada adaptativa. Uma legenda textual é uma sequência de vetores, um por token vindo de um codificador de texto congelado, e para ela a atenção cruzada é o caminho natural. Na *atenção cruzada*, os $m$ tokens de imagem fornecem as consultas e os $n$ tokens da legenda fornecem as chaves e os valores, de modo que a saída tem uma linha por token de imagem, preservando a forma da imagem :cite:`Rombach.Blattmann.Lorenz.ea.2022`; o DiT multimodal de :citet:`Esser.Kulal.Blattmann.ea.2024`, por sua vez, reúne tokens de imagem e de legenda em uma única sequência. Descartar a legenda aleatoriamente durante o treinamento faz da legenda vazia o rótulo nulo da orientação livre de classificador (:numref:`subsec_diffusion-images-guided`).

<!--en:b5a2fb8a-->
![O transformer de difusão. À esquerda: patches $4 \times 4$ tornam-se 49 tokens com posições aprendidas. Ao centro: um bloco DiT; a condição $\mathbf{c}$, soma dos embeddings de tempo e de rótulo, define um deslocamento, uma escala e uma porta para cada subcamada, e as portas começam em zero. À direita: uma normalização de camada adaptativa final e uma camada linear inicializada em zero mapeiam cada token em seu patch.](../img/mdl-diffusion-dit-block.svg)

<!--en:1a2041f2-->
`DiTBlock` constrói o bloco a partir do `ViTBlock` da :numref:`sec_vision-transformer`, usando `ada` como transformação linear.

<!--en:acf5df53-->
`DiT` adiciona o embedding de patches, as posições aprendidas, os embeddings de tempo e de rótulo, além da normalização de camada adaptativa e da camada linear finais.

<!--en:d3e06193-->
Construímos um DiT de largura 256 e profundidade 6 com quatro cabeças e passamos oito imagens e instantes por ele.

<!--en:f84afe55-->
A saída sem treinamento é exatamente zero, como prometido. O DiT possui 7.39 milhões de parâmetros, seis vezes mais que a U-Net; ainda assim, o experimento de escalonamento abaixo mostra que ambos têm custo aritmético por passo quase igual. A diferença está em como cada arquitetura usa seus pesos: uma convolução aplica poucos pesos a cada uma de muitas posições, enquanto o DiT aplica muitos pesos a apenas 49 tokens.

<!--en:aedce44e-->
### Escalando com o Poder Computacional

<!--en:d952acb2-->
O transformer é melhor do que a U-Net? Em um único tamanho, a pergunta não tem resposta geral, já que uma rede maior de qualquer tipo supera uma menor. O que importa é como cada arquitetura melhora à medida que cresce. :citet:`Peebles.Xie.2023` treinaram DiTs de quatro tamanhos com três tamanhos de patch cada. Para um número fixo de passos de treinamento, a FID caiu consistentemente conforme aumentava a aritmética por passagem direta da rede, viesse esse aumento de uma rede maior ou de patches menores. O maior modelo deles, treinado por sete milhões de passos, estabeleceu um novo recorde de FID no ImageNet condicional por classe em $256 \times 256$.

<!--en:d503c5f7-->
Repetimos a medição em nossa escala para ambos os backbones. Dois DiTs crescem juntos em largura e profundidade, mantendo 64 dimensões por cabeça como na maioria dos modelos do artigo: DiT-S (largura 128, profundidade 4, duas cabeças) e DiT-M, o modelo acima. Duas U-Nets dobram seus canais, de `ch=32` até o `ch=64` do modelo em pixels anterior. Cada rede é treinada em pixels com a mesma perda e a mesma receita por 20 000 atualizações, duas vezes a partir de sementes distintas, e medimos seu porte pelos FLOPs de um passo de treinamento.

<!--en:c191b609-->
Traçamos a FD média das duas execuções de cada modelo em função de seus FLOPs por passo, em eixos logarítmicos.

<!--en:d99ede63-->
Cada diferença abaixo equivale a pelo menos o dobro da variação entre as duas execuções de cada modelo envolvido, portanto três conclusões são sólidas. A primeira é surpreendente. O DiT-S tem tantos parâmetros quanto a U-Net com `ch=64`, 1.26 contra 1.20 milhão, mas apresenta o triplo da FD; o DiT-M, com seis vezes mais parâmetros, ainda fica atrás dela. Em peças de vestuário $28 \times 28$, os vieses indutivos embutidos em uma convolução valem mais do que multiplicar por seis o número de parâmetros.

<!--en:c6692f6d-->
Medida por custo computacional, a U-Net continua à frente nos dois níveis, embora por margem menor. Na ponta menor, a U-Net com `ch=32`, a cerca de 50 GFLOP por passo, marca cerca de 2.5, enquanto o DiT-S, com um terço a menos de aritmética, marca de 4.5 a 4.9. Perto de 200 GFLOP, a U-Net marca cerca de 1.5 e o DiT-M, de 1.7 a 1.9. Em compensação, o transformer ganha mais à medida que cresce: multiplicar a computação por 5.8 divide a FD do DiT por 2.5 a 2.8, enquanto multiplicar a computação por quatro divide a da U-Net por cerca de 1.65. Sua reta no gráfico é a mais inclinada.

<!--en:3ceb1ea8-->
As linhas abaixo exibem as oito primeiras amostras do DiT-S, do DiT-M e das duas U-Nets, geradas a partir do mesmo ruído.

<!--en:4bc12576-->
Os quatro modelos desenham em geral a mesma peça em cada coluna, pois cada um integra uma EDO que leva uma imagem de ruído em uma imagem específica; em uma ou duas colunas a própria peça muda. Quase nada nessas oito colunas indicaria que a linha superior tem o triplo da FD da linha inferior. A distância de Fréchet compara milhares de amostras por meio das características de um classificador; nossos olhos comparam oito.

<!--en:ab886351-->
Nossos quatro pontos não bastam para demonstrar a propriedade que consagrou o transformer em grande escala: a de continuar melhorando ao longo de várias ordens de grandeza de computação com uma receita tão simples quanto torná-lo mais largo e mais profundo. Essa tendência é a de Peebles e Xie, não a nossa. Nosso gráfico mostra a inclinação mais acentuada, mas não o cruzamento das curvas. O que torna o transformer atraente além dessa tendência é o fato de sua aritmética executar como grandes produtos de matrizes, permitindo aproveitar diretamente os métodos que treinam modelos de linguagem em larga escala.

<!--en:84e1dd3c-->
## Escolha de Representação e Backbone

<!--en:b4a2cb96-->
As duas metades desta seção encontram-se em um último experimento. O transformer ajuda no espaço latente? Treinamos o DiT-M nos latentes com patches de tamanho 1, de modo que ele vê 49 tokens, tal como nos pixels, e gasta a mesma aritmética por passo — de doze a dezessete vezes a da U-Net latente.

<!--en:9f37d6f5-->
O DiT-M latente atinge uma FD em torno de 2 (de 1.8 a 2.2), praticamente igual à das U-Nets latentes (de 1.9 a 2.2) e, como elas, estaciona em cerca de três vezes a FD de reconstrução. Tampouco o latente ajuda o transformer aqui, já que sob o mesmo custo computacional o DiT-M latente não supera o modelo em pixels, e o melhor modelo em pixels bate todos os modelos latentes da seção.

<!--en:ce7fc6ea-->
Quando, afinal, um latente compensa seu autoencoder? Sua economia cresce com o número de pixels, ao passo que seus custos — a distorção do autoencoder e um problema de modelagem mais difícil — não crescem na mesma proporção. Em $512 \times 512$, uma U-Net sobre o latente do Stable Diffusion opera em 64 vezes menos posições, e sua aritmética cai aproximadamente por esse mesmo fator: nossa U-Net em pixels precisou de 13 a 18 vezes a aritmética da U-Net latente para dezesseis vezes mais posições. Essa economia vale em cada atualização de treinamento e em cada um dos cinquenta passos de amostragem e, nessa resolução, supera com folga os custos do autoencoder.

<!--en:8626af46-->
Para um transformer, a conta aritmética é outra. Com patches de tamanho 2 sobre o latente $64 \times 64 \times 4$, um DiT vê 1024 tokens; com patches de tamanho 16 diretamente nos pixels, vê os mesmos 1024 tokens quase pelo mesmo custo (Exercício :exref:`ex_latent-compression-arithmetic`). O autoencoder não economiza tokens para o transformer: ele substitui um embedding linear de $16 \cdot 16 \cdot 3 =
768$ valores brutos de pixels por um embedding não linear aprendido. Um embedding linear de tantos valores lida mal com o ruído, que preenche todas as 768 dimensões enquanto a imagem reside perto de um conjunto de dimensão muito menor. Dois projetos recentes constroem transformers em pixels contornando esse obstáculo. :citet:`Li.He.2026` mantêm os patches grandes e preveem a imagem limpa em vez do ruído ou da velocidade (Exercício :exref:`ex_latent-large-patches`), e transformers em ampulheta :cite:`Crowson.Baumann.Birch.ea.2024` adotam a forma multirresolução da U-Net com atenção apenas local nos níveis finos, de modo que seu custo cresce apenas linearmente com o número de pixels.

<!--en:00e49096-->
Em síntese: para imagens de baixa resolução nas quais a difusão no espaço de pixels cabe no orçamento computacional, aplique difusão diretamente aos pixels com uma U-Net. Para imagens de alta resolução, aplique difusão aos latentes de um autoencoder levemente regularizado por KL, tratando o autoencoder como parte central do pipeline generativo que governa tanto a distorção de reconstrução quanto a modelabilidade latente, e adote um backbone DiT ao escalar para grandes orçamentos computacionais.

<!--en:30ac03ff-->
## Resumo

<!--en:df3b398f-->
A difusão latente comprime imagens por meio de um autoencoder regularizado por KL em uma grade espacial de menor dimensão, reescala os latentes para desvio padrão unitário e executa a regressão padrão de difusão ou de flow matching no espaço latente. O autoencoder equilibra taxa (dimensão latente), distorção (FD de reconstrução) e modelabilidade (quão facilmente o modelo de difusão aprende a distribuição latente): elevar o peso KL $\beta$ torna o decodificador mais tolerante a perturbações aleatórias nos latentes, mas degrada tanto a qualidade de reconstrução quanto a FD das amostras geradas. Quanto ao próprio backbone de remoção de ruído, um transformer de difusão (DiT) tokeniza a imagem ou grade latente em patches e injeta condicionamento via `adaLN-Zero`, uma normalização de camada adaptativa com portas residuais inicializadas em zero. Em orçamentos computacionais modestos sobre imagens $28 \times 28$, a U-Net convolucional supera o DiT com os mesmos FLOPs, enquanto o DiT apresenta uma curva de melhoria mais acentuada conforme cresce a computação por passo.

<!--en:2294243a-->
## Exercícios

<!--en:59096950-->
1. **A escala dos latentes.** O caminho linear mistura os dados com ruído de variância unitária.
    1. Suponha que cada valor latente tenha desvio padrão $\varsigma$ em vez de um. Mostre que sua razão sinal-ruído no instante $t$ é $\varsigma^2 (1 - t)^2 / t^2$, de modo que a log-SNR sofre um deslocamento de $\log \varsigma^2$ em todos os instantes.
    1. Em qual instante um latente com $\varsigma = 5$ apresenta a mesma razão sinal-ruído que um latente com $\varsigma = 1$ apresenta em $t = \tfrac12$? Que fração de instantes de treinamento sorteados uniformemente passa então a cair onde o sinal ainda domina o ruído?
    1. [code] Treine a U-Net latente em latentes multiplicados por $5c$ em vez de $c$ e compare a FD decodificada. Relacione o resultado à maneira como o cronograma se desloca conforme a resolução (:numref:`subsec_diffusion-design-space-scales`).
   :exlabel:`ex_latent-scale-factor`

<!--en:cf232065-->
1. **Tokens em alta resolução.** O autoencoder do Stable Diffusion mapeia uma imagem $512 \times 512 \times 3$ em $64 \times 64 \times 4$.
    1. Quantos tokens um DiT vê com patches de tamanho 2 sobre o latente, e com patches de tamanho 16 sobre os pixels? Quantos números cada token carrega nos dois casos?
    1. Um bloco DiT de largura $d$ possui cerca de $12 d^2$ pesos, e um passo de treinamento custa cerca de seis FLOPs por peso e por token, somados à atenção. Estime os FLOPs de um passo de treinamento em um lote de 256 para um DiT de largura 1152 e profundidade 28 sobre os latentes com patch 2. Qual é o peso relativo da parcela de atenção?
    1. Repita a estimativa para patch 16 sobre os pixels. Quanto do custo do passo o autoencoder economiza para o transformer, e quanto economiza para uma U-Net, cujo custo cresce com o número de posições?
   :exlabel:`ex_latent-compression-arithmetic`

<!--en:2883ca35-->
1. [code] **Largura e peso do autoencoder.** A taxa e o peso KL são os dois ajustes principais do autoencoder.
    1. Treine autoencoders com 2, 4 e 8 canais latentes e informe a FD de reconstrução de cada um e a FD decodificada de uma U-Net latente treinada sobre cada um. Qual dos dois números varia mais, e a diferença entre eles diminui à medida que o latente cresce? O que isso sugere sobre os quatro canais do autoencoder do Stable Diffusion e os 16 ou mais adotados em modelos posteriores?
    1. Estenda o teste de latentes perturbados desta seção para $\beta \in \{0, 10^{-2}\}$ e imprima também o desvio padrão latente, o desvio padrão do codificador e o excesso de curtose. Com $\beta = 0$, nada prende a escala dos latentes a um. Por que o fator de escala $c$ ainda os torna utilizáveis?
    1. Treine U-Nets latentes em ambos os novos autoencoders. A ordenação observada no texto — menor peso KL gerando amostras melhores — mantém-se até $\beta = 0$?
   :exlabel:`ex_latent-bottleneck`

<!--en:4a9dd609-->
1. [code] **Por que começar em zero.** Substitua a inicialização em zero das camadas `ada` em `d2l.DiTBlock` e `d2l.DiT` pela inicialização padrão do framework.
    1. Imprima a magnitude da saída da rede não treinada para ambas as inicializações.
    1. Treine ambos os modelos DiT-M por 2000 atualizações e trace suas perdas. Explique a diferença a partir da função identidade na inicialização.
   :exlabel:`ex_latent-zero-gate`

<!--en:8b81a146-->
1. **Atenção cruzada como consulta a tabela.** Tokens de imagem $\mathbf{Y} \in \mathbb{R}^{m \times d}$ consultam tokens de legenda $\mathbf{X} \in \mathbb{R}^{n \times d}$: as consultas são $\mathbf{Q} = \mathbf{Y}\mathbf{W}_q$, as chaves $\mathbf{K} = \mathbf{X}\mathbf{W}_k$ e os valores $\mathbf{V} = \mathbf{X}\mathbf{W}_v$, e a camada produz $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$.
    1. Mostre que cada posição da imagem recebe uma combinação convexa dos vetores de valor da legenda. Com uma legenda vazia de um único token, mostre que todas as posições recebem o mesmo vetor, de modo que a previsão incondicional da orientação enxerga a atenção cruzada como um deslocamento constante aprendido.
    1. Suponha que os valores fossem calculados a partir da imagem, $\mathbf{V} = \mathbf{Y}\mathbf{W}_v$. O que dá errado com as formas quando $m \neq n$, e o que tal camada calcularia quando $m = n$?
    1. Na atenção cruzada, as chaves e os valores da legenda não dependem de $\mathbf{x}_t$; em um DiT multimodal, os tokens da legenda são atualizados pelos tokens da imagem em cada bloco. Para uma legenda de 77 tokens, 1024 tokens de imagem e 50 passos com orientação, quais cálculos do lado da legenda um modelo com atenção cruzada pode fazer uma única vez por amostra, e que fração dos cálculos por token de um DiT multimodal pertence à legenda?

    *O item (b) foi adaptado de CMU 10-423/623, [Generative AI](https://www.cs.cmu.edu/~mgormley/courses/10423/), Homework 4, questão 2.3 (primavera de 2026).*
   :exlabel:`ex_latent-cross-attention`

<!--en:52bc1f44-->
1. [code] **Patches grandes e o alvo de imagem limpa.** ● Treine `DiT` em pixels com `patch_size=7`, de modo que cada um de seus 16 tokens carregue 49 valores de pixel, na largura 32 com uma cabeça e na largura 256, por 10 000 atualizações cada. Dê a cada largura duas parametrizações de saída sob a mesma perda de velocidade: a rede produz diretamente a velocidade, ou produz $\hat{\mathbf{x}}_0$ e a velocidade é formada como $(\mathbf{x}_t - \hat{\mathbf{x}}_0)/t$, com $t$ limitado inferiormente em $0.05$.
    1. Informe a FD dos quatro modelos em uma tabela $2 \times 2$.
    1. A saída de imagem limpa ajuda na largura 32, na qual um token carrega mais valores do que o número de canais da rede, e a diferença diminui na largura 256?
    1. Explique o resultado usando o argumento da :numref:`sec_diffusion-design-space`: uma imagem reside perto de um conjunto de dimensão muito inferior à sua contagem de pixels, ao passo que o ruído preenche todas as dimensões. Compare com o achado de :citet:`Li.He.2026`.
   :exlabel:`ex_latent-large-patches`

<!--en:babfd9db-->
[Discussões](https://d2l.discourse.group/t/36892)

<!--en:74e0d6a5-->
Difusão Latente e Transformers de Difusão (DiT)<br>**compressão perceptual (VAE) · taxa–distorção–modelabilidade · reescalonamento latente · tokens de patches e adaLN-Zero · escalonamento de U-Net vs. DiT**

<!--en:06d6c5fe-->
::: {.slide title="Por Que a Difusão no Espaço de Pixels Esbarra no Custo Computacional"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:71e64ad8-->
- **Escalonamento espacial quadrático e quártico:** uma imagem $512 \times 512 \times 3$ possui $786{,}432$ valores ($1{,}000\times$ mais que $28 \times 28$); a autoatenção escala como $(HW)^2$ ao longo de todos os $50$ passos de amostragem.

<!--en:69aae63c-->
- **Bits imperceptíveis de alta frequência:** a maioria das dimensões de pixels carrega granulação fina que observadores humanos mal notam.

<!--en:b407520e-->
- **Dois avanços decisivos:** comprimir via um autoencoder perceptual em latentes (Rombach et al., 2022) e substituir U-Nets por Transformers de Difusão sobre tokens de patches (Peebles e Xie, 2023).

<!--en:ed6a8906-->
::: {.slide title="Compressão Perceptual vs. Compressão Semântica"}

<!--en:fc943e9d-->
[O Pipeline de Difusão Latente]{.kicker}

<!--en:1d75dc3c-->
A difusão latente fatora a geração de imagens em um **autoencoder perceptual** congelado $(\mathcal{E}, \mathcal{D})$ e um **modelo de difusão latente** treinado em $\mathbf{z}_0 = \mathcal{E}(\mathbf{x}_0)$:

<!--en:69a89b46-->
- **Razões de compressão espacial:**
  - *Benchmark no Fashion-MNIST:* $28 \times 28 \times 1$ ($784$ pixels) $\to$ $7 \times 7 \times 4$ ($196$ latentes, compressão de $4\times$, $16\times$ menos posições espaciais).
  - *Stable Diffusion:* $512 \times 512 \times 3$ ($786{,}432$ valores) $\to$ $64 \times 64 \times 4$ ($16{,}384$ latentes, **compressão de $48\times$**, $64\times$ menos posições espaciais).

<!--en:1291462e-->
- **A contrapartida tripla (Dieleman, 2025):**
  - **Taxa:** número de dimensões latentes ($196$).
  - **Distorção:** perda de reconstrução do decodificador $\mathcal{D}(\mathcal{E}(\mathbf{x}_0))$ vs. $\mathbf{x}_0$.
  - **Modelabilidade:** quão facilmente o modelo de difusão aprende a distribuição latente.

<!--en:d14041c3-->
::: {.slide title="Regularizando o Espaço Latente do Autoencoder"}

<!--en:52b08bb2-->
[Por Que Autoencoders Simples Falham na Difusão]{.kicker}

<!--en:9621ce66-->
- **Três requisitos para latentes adequados à difusão:** (1) escala unitária compatível com $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, (2) ausência de valores discrepantes de cauda pesada e (3) uma variedade suave de decodificação via $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$.

<!--en:30d38158-->
- **Ponderação KL leve ($\beta = 10^{-4}$):** ancora a escala perto de $1$ e impede que o ruído do codificador colapse para zero ($s_j \to 0$), preservando reconstruções nítidas.

<!--en:9638303a-->
::: {.slide title="Implementando o Autoencoder Regularizado por KL" only="pytorch"}

<!--en:b6fd9d82-->
[Codificador e Decodificador Convolucionais Residuais]{.kicker}

<!--en:80aa98bc-->
O `Autoencoder` aplica subamostragem $28 \times 28 \times 1 \to 14 \times 14 \to 7 \times 7 \times 8$ (dividindo em $4$ canais de média e $4$ canais de log-variância limitada) e espelha a hierarquia no decodificador:

<!--en:35f34d55-->
::: {.slide title="Implementando o Autoencoder Regularizado por KL" only="jax"}

<!--en:b6fd9d82-2-->
[Codificador e Decodificador Convolucionais Residuais]{.kicker}

<!--en:80aa98bc-2-->
O `Autoencoder` aplica subamostragem $28 \times 28 \times 1 \to 14 \times 14 \to 7 \times 7 \times 8$ (dividindo em $4$ canais de média e $4$ canais de log-variância limitada) e espelha a hierarquia no decodificador:

<!--en:83ebf44d-->
::: {.slide title="Reconstruções do Autoencoder e Referência de Distorção"}

<!--en:b8fc1ea1-->
[Medindo a Qualidade de Reconstrução no Fashion-MNIST]{.kicker}

<!--en:0147e25e-->
Treina-se o `Autoencoder` convolucional residual ($2.4\text{M}$ de parâmetros) por $20{,}000$ atualizações do Adam com decaimento por cosseno em $\beta = 10^{-4}$ e avaliam-se $5{,}000$ reconstruções de teste contra o piso real-vs.-real de FD para $5{,}000$ imagens ($0.17$):

<!--en:0a8301ac-->
**A referência de reconstrução ($\mathrm{FD} \approx 0.65$–$0.80$):** se um modelo de difusão latente gerasse a distribuição latente exata do codificador, decodificar suas amostras produziria essa FD de reconstrução.

<!--en:21be4406-->
::: {.slide title="Calibrando Escala Latente e Curtose das Caudas"}

<!--en:b0a9ba84-->
[Alinhando ao Cronograma de Ruído de Variância Unitária]{.kicker}

<!--en:cabf546c-->
- **Fator de escala obrigatório $c = 1/\mathrm{std}(\mathbf{z})$:** latentes não reescalados com desvio padrão $\varsigma$ deslocam a log-SNR em $+\log \varsigma^2$ (o $\varsigma \approx 5.5$ do Stable Diffusion usa $c = 0.18215$ para evitar um deslocamento de $+3.4\text{ nat}$).

<!--en:44b2f62c-->
- **Caudas subgaussianas:** excesso de curtose $\le 0$ confirma que a penalidade KL eliminou valores discrepantes de cauda pesada.

<!--en:8554a7bc-->
::: {.slide title="U-Net em Pixels vs. U-Net Latente: Qualidade e FLOPs"}

<!--en:2c554576-->
[Executando o Mesmo Flow Matching no Espaço Latente]{.kicker}

<!--en:d005019c-->
Com latentes reescalados $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi) \in \mathbb{R}^{4 \times 7 \times 7}$, a perda de regressão de velocidade $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{z}_t, t) - (\boldsymbol\epsilon - \mathbf{z}_0)\|^2$ e o amostrador da EDO por Euler de 50 passos executam sem alterações:

<!--en:ba370568-->
- **Redução de $>13\times$ no custo computacional por passo:** a U-Net latente (entrada $7 \times 7$) requer apenas **$\approx 12$–$15\text{ GFLOP}$** por passo de treinamento vs. **$\approx 200\text{ GFLOP}$** para a U-Net em pixels (entrada $28 \times 28$).

<!--en:8df8678b-->
- **A lacuna de modelabilidade em $28 \times 28$:** amostras latentes decodificadas marcam $\mathrm{FD} \approx 2.0$–$2.2$ vs. $\approx 1.5$ para a U-Net em pixels e $\approx 0.7$ para as reconstruções do autoencoder.

<!--en:bbed38e7-->
::: {.slide title="Diagnosticando a Lacuna Latente: Erro do Decodificador vs. da Difusão"}

<!--en:61ec7853-->
[Testando um Peso KL 10× Maior (β = 10⁻³)]{.kicker}

<!--en:e1b3f5d6-->
Por que amostras decodificadas de difusão latente marcam $\mathrm{FD} \approx 2.0$ quando as reconstruções marcam $\approx 0.7$? Testam-se duas hipóteses concorrentes treinando um segundo autoencoder `ae_10` com peso KL $10\times$ maior ($\beta = 10^{-3}$):

<!--en:654a0d37-->
- **Hipótese A: intolerância do decodificador:** em $\beta = 10^{-4}$, o codificador borra os códigos em apenas $\mathbf{s}/\mathrm{std}(\boldsymbol\mu) \approx 3\%$, de modo que o decodificador poderia degradar latentes ligeiramente fora da variedade produzidos pelo modelo de difusão.

<!--en:376d8efb-->
- **Hipótese B: erro de modelagem da difusão latente:** a própria U-Net de difusão comete erros distribucionais expressivos no código latente comprimido $7 \times 7 \times 4$.

<!--en:f248b576-->
::: {.slide title="Tolerância a Perturbações vs. Qualidade Fim a Fim das Amostras"}

<!--en:822f9bb4-->
[A Contrapartida de Modelabilidade de Dieleman em Ação]{.kicker}

<!--en:7bb97652-->
Treinar duas U-Nets latentes (sementes 10, 11) nos latentes de cada autoencoder esclarece qual hipótese explica a lacuna:

<!--en:2bf3e612-->
- **$\beta = 10^{-3}$ torna o decodificador tolerante a ruído aleatório:** somar ruído gaussiano $\sigma = 0.5$ a latentes reais de teste degrada `ae_10` para apenas $\mathrm{FD} \approx 1.3$ (enquanto o decodificador com $\beta = 10^{-4}$ salta para $\mathrm{FD} > 3.0$).

<!--en:b866529e-->
- **Ainda assim, $\beta = 10^{-3}$ gera amostras de difusão fim a fim *piores* ($\mathrm{FD} \approx 2.7$ vs. $2.1$):** como uma perturbação aleatória de $50\%$ nos latentes de `ae_10` custa apenas $1.3$ de FD enquanto U-Nets latentes treinadas marcam cerca de $2.7$, a lacuna decorre de **erro de modelagem da difusão latente**, e não de fragilidade do decodificador.

<!--en:aac03969-->
- **Conclusão:** mantenha leve o peso KL do autoencoder ($\beta = 10^{-4}$) para que as reconstruções permaneçam nítidas e os canais latentes continuem fáceis de modelar.

<!--en:57c617a3-->
::: {.slide title="Transformers de Difusão (DiT): Dividindo Imagens em Patches"}

<!--en:8a135cce-->
[Substituindo Convoluções por Atenção em Sequência]{.kicker}

<!--en:7d317e6c-->
- **Tokenização por patches (`PatchEmbedding`):** uma convolução $p \times p$ com stride $p$ particiona $H \times W \times C$ em $L = (H/p)(W/p)$ tokens de dimensão $d$ ($L = 49$ para pixels $28 \times 28$ com $p = 4$, ou latentes $7 \times 7$ com $p = 1$).

<!--en:5729466a-->
- **Atenção quadrática governada por $p$:** a autoatenção escala como $L^2 = (HW/p^2)^2$ ($p = 1$ em pixels $28 \times 28$ custa $256\times$ mais FLOPs de atenção do que $p = 4$).

<!--en:41441b5d-->
- **Cabeça linear de reconstrução dos patches:** projeta cada token $\mathbb{R}^d \to \mathbb{R}^{p^2 C}$ e remodela de volta para $(H, W, C)$.

<!--en:0fbf0bc5-->
::: {.slide title="Condicionando Transformers via adaLN-Zero"}

<!--en:e48edd75-->
[Normalização de Camada Adaptativa com Portas Inicializadas em Zero]{.kicker}

<!--en:3532f00a-->
Como o instante $t$ e o rótulo de classe $y$ devem modular cada bloco Transformer? Peebles e Xie (2023) mostraram que a **normalização de camada adaptativa com portas inicializadas em zero (`adaLN-Zero`)** supera atenção cruzada e concatenação de tokens:

<!--en:423d4fee-->
- **Seis vetores de modulação por bloco:** uma camada linear sobre $\mathrm{SiLU}(\mathbf{c})$ produz $(\mathbf{b}_1, \mathbf{a}_1, \mathbf{g}_1, \mathbf{b}_2, \mathbf{a}_2, \mathbf{g}_2) \in \mathbb{R}^{6d}$ compartilhados entre todos os $L$ tokens.

<!--en:c1659b5b-->
- **Inicialização como identidade (`Zero`):** inicializar com **zero** as camadas lineares `ada` e a projeção final de saída define $\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$, de modo que cada bloco começa como uma aplicação identidade exata e a rede não treinada produz $\mathbf{0}$ em toda parte.

<!--en:8d50322e-->
::: {.slide title="Implementando DiTBlock com adaLN-Zero"}

<!--en:4ec82074-->
[Estendendo ViTBlock com Modulação Inicializada em Zero]{.kicker}

<!--en:92d2889c-->
`DiTBlock` desativa os parâmetros afins internos de `LayerNorm` e prevê seis vetores de modulação `(shift1, scale1, gate1, shift2, scale2, gate2)` a partir do vetor de condição `c`:

<!--en:79db20af-->
::: {.slide title="Condicionamento por Texto: Atenção Cruzada vs. DiT Multimodal"}

<!--en:398b9960-->
[Condicionando em Sequências de Tokens de Comprimento Variável]{.kicker}

<!--en:396204d2-->
- **Consulta por atenção cruzada (Rombach et al., 2022):** tokens de imagem fornecem consultas $\mathbf{Q}$; embeddings de texto congelados fornecem chaves/valores $\mathbf{K}, \mathbf{V}$ (pré-computados uma única vez por prompt fora do laço de amostragem de 50 passos).

<!--en:559a431e-->
- **DiT Multimodal Conjunto (MM-DiT; Esser et al., 2024):** concatena $m$ tokens de imagem e $n$ tokens de texto em uma única sequência de comprimento $m + n$ para autoatenção bidirecional em cada bloco.

<!--en:a8b2540f-->
::: {.slide title="Verificando Formas, Parâmetros e Inicialização em Zero do DiT"}

<!--en:53a01b93-->
[Reuso de Pesos em Convoluções vs. Transformers]{.kicker}

<!--en:9c1ed749-->
Passar um lote de $8$ imagens pelo `DiT` de 6 blocos e largura 256 (`patch_size = 4`, $4$ cabeças) confirma as formas dos tokens e a inicialização exata em zero:

<!--en:b3a95bd7-->
- **Por que o DiT-M tem $6\times$ mais parâmetros ($7.39\text{M}$) que a U-Net ($1.20\text{M}$) com FLOPs semelhantes:** convoluções da U-Net em resolução total reutilizam um minúsculo kernel $3 \times 3$ ao longo de $28 \times 28 = 784$ posições espaciais, enquanto o DiT aplica grandes matrizes densas $d \times 4d$ sobre apenas $L = 49$ tokens de patches.

<!--en:770691a6-->
::: {.slide title="Comparação de Escalonamento: U-Net vs. DiT em Difusão de Pixels"}

<!--en:9edbf7d9-->
[Parâmetros vs. GFLOPs por Passo no Fashion-MNIST]{.kicker}

<!--en:670991ae-->
Treinam-se dois tamanhos de Transformer (`DiT-S`: largura 128, profundidade 4; `DiT-M`: largura 256, profundidade 6) e duas larguras de U-Net (`ch = 32` e `ch = 64`) em pixels por $20{,}000$ atualizações em duas sementes cada:

<!--en:604d1fe0-->
- **Em pequena escala, o viés indutivo convolucional vence:** `DiT-S` ($1.26\text{M}$ de parâmetros) iguala a `U-Net 64` ($1.20\text{M}$ de parâmetros) em número de parâmetros, mas apresenta **FD $3\times$ maior** ($\approx 4.7$ vs. $1.5$).

<!--en:245fa1af-->
- **Inclinação de escalonamento computacional mais íngreme no DiT:** escalar a computação do DiT em $5.8\times$ reduz a FD em **$2.7\times$** ($4.7 \to 1.8$), enquanto escalar a computação da U-Net em $4\times$ reduz a FD em **$1.65\times$** ($2.5 \to 1.5$).

<!--en:9c1b06dd-->
::: {.slide title="Visualizando Amostras entre Backbones e Escalas"}

<!--en:9f804295-->
[Comparando DiT-S, DiT-M, U-Net 32 e U-Net 64]{.kicker}

<!--en:60d6d44f-->
Oito amostras geradas a partir do mesmo ruído inicial nos quatro modelos em pixels mostram o alinhamento de suas trajetórias de EDO:

<!--en:728a8c96-->
- **Mapeamento compartilhado da EDO:** em quase todas as colunas, ambos os DiTs e ambas as U-Nets mapeiam o mesmo ruído inicial na mesma peça e pose: os quatro aproximam a mesma EDO de fluxo de probabilidade.

<!--en:440f6e4f-->
- **Por que a inspeção visual precisa da FD:** embora 8 miniaturas pareçam visualmente comparáveis entre a linha 1 (`DiT-S`, $\mathrm{FD} \approx 4.7$) e a linha 4 (`U-Net 64`, $\mathrm{FD} \approx 1.5$), a FD sobre $5{,}000$ amostras detecta distorções sutis de borda e desvios de covariância.

<!--en:6845be1f-->
::: {.slide title="Combinando Latentes e Transformers: Quando Cada Um Vence" layout="tight"}

<!--en:f15aef4a-->
[Matriz de Decisão Arquitetural]{.kicker}

<!--en:b69861f9-->
- **Baixa resolução ($\le 64^2$):** use **U-Net em pixels**; os FLOPs em pixels são baratos e evitam a lacuna de modelabilidade do autoencoder ($\mathrm{FD} \approx 1.5$ vs. $2.0$).

<!--en:8e1e9424-->
- **Alta resolução ($512^2+$) em larga escala:** use **DiT latente ($p=2$)**; reduz as posições espaciais em $64\times$, enquanto os tokens do Transformer escalam de forma limpa com os GFLOPs.

<!--en:70b94762-->
- **DiTs em pixels com patches grandes (Li e He, 2026):** preveem a imagem limpa $\hat{\mathbf{x}}_0$ para projetar fora o ruído ortogonal de alta dimensão.

<!--en:8c44d4c2-->
::: {.slide title="Combinando Latentes e Transformers: Quando Cada Um Vence (Código)" layout="tight"}

<!--en:f15aef4a-2-->
[Matriz de Decisão Arquitetural]{.kicker}

<!--en:0d017295-->
::: {.slide title="Teste de Conceitos: Escala Latente, adaLN-Zero e Tokens"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:560552b6-->
Teste sua compreensão dos autoencoders de difusão latente e dos Transformers de Difusão:

<!--en:14ca7d79-->
1. **O fator de escala $0.18215$ do Stable Diffusion:** o Stable Diffusion multiplica os latentes de seu autoencoder por $c = 0.18215$ antes de somar ruído gaussiano de variância unitária. Qual era o desvio padrão bruto $\varsigma$ dos latentes, e em quantos nats omitir $c$ deslocaria a log-SNR $\lambda_t$?

<!--en:3ef0e43b-->
2. **Inicialização parcial em zero no DiT:** suponha que a porta `ada` de cada `DiTBlock` comece em zero e que a modulação da normalização final comece em zero, *exceto* a camada linear final de saída `self.out`, que usa inicialização aleatória padrão. O que o DiT não treinado produz no instante $t$?

<!--en:557b98b6-->
**Respostas:**

<!--en:80cf7ccb-->
1. O desvio padrão bruto dos latentes era $\varsigma = 1 / 0.18215 \approx \mathbf{5.49}$ (variância $\varsigma^2 \approx 30.1$). Omitir $c$ infla a variância do sinal em $30\times$ em todo $t$, deslocando $\lambda_t$ para cima em $+\log(30.1) \approx \mathbf{+3.4\text{ nats}}$.

<!--en:d5a47a12-->
2. Cada `DiTBlock` calcula exatamente a identidade ($\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$), logo a rede produz `self.out(self.ln(patch(x) + pos))` — uma projeção linear **não nula** dos patches de entrada normalizados que é completamente **independente do instante $t$**.

<!--en:a993a288-->
::: {.slide title="Teste de Conceitos: Escala Latente, adaLN-Zero e Tokens (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:e5b470e9-->
3. **Contagem de tokens e escalonamento da atenção em $1024 \times 1024$:** usando um autoencoder com subamostragem de $8\times$ e patches latentes $2 \times 2$ ($p = 2$), quantos tokens $L$ um DiT processa em uma imagem $1024 \times 1024$ em comparação com $512 \times 512$, e por qual fator aumenta o custo da autoatenção?

<!--en:23db34b8-->
**Resposta:**

<!--en:cf736bda-->
3. A grade latente é $128 \times 128 \times 4$, logo $p = 2$ produz $L = 64^2 = \mathbf{4{,}096\text{ tokens}}$ ($4\times$ os $1{,}024$ tokens em $512^2$), elevando o custo quadrático $O(L^2)$ da autoatenção em **$16\times$**.

<!--en:aa6b5dac-->
::: {.slide title="Resumo: Difusão Latente e Backbones Transformer"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:32bcc062-->
| Componente / conceito | Forma matemática / arquitetural | Resultado empírico na §{sec_diffusion-latent} | Recomendação de projeto |

<!--en:5d245b9b-->
| **Autoencoder perceptual** | $\frac{1}{d}\|\mathbf{x} - \hat{\mathbf{x}}\|^2 + \frac{\beta}{d_z}D_{\mathrm{KL}}(\mathcal{N}(\boldsymbol\mu, \mathbf{s}^2) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I}))$ | $\beta = 10^{-4}$ dá $\mathrm{FD}_{\textrm{rec}} \approx 0.7$, curtose $\le 0$ | Mantenha leve o peso KL ($\beta \approx 10^{-4}$) para preservar a modelabilidade |

<!--en:1df2d269-->
| **Reescalonamento latente** | $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi), \quad c = 1 / \mathrm{std}(\mathbf{z})$ | $c \approx 1.05$ aqui ($c = 0.18215$ no Stable Diffusion) | Obrigatório para alinhar a variância do sinal latente ao ruído unitário $\boldsymbol\epsilon$ |

<!--en:8ff1bbb8-->
| **U-Net latente ($7 \times 7 \times 4$)** | Flow matching de velocidade padrão sobre $\mathbf{z}_t$ | Reduz o custo por passo em **$13\text{--}17\times$** ($200 \to 12\text{ GFLOP}$) | Essencial para modelos convolucionais em alta resolução ($512^2+$) |

<!--en:760381f0-->
| **Divisão em patches no DiT** | Convolução com stride $p$ $\to L = (H/p)(W/p)$ tokens | $p = 4$ mapeia $28 \times 28$ em $L = 49$ tokens ($16$ pixels cada) | Escolha $p$ equilibrando atenção quadrática $O(L^2)$ vs. dimensão do patch |

<!--en:c0a32bca-->
| **Modulação `adaLN-Zero`** | $\mathbf{X} + \mathbf{g} \odot f\big(\mathrm{LN}(\mathbf{X}) \odot (\mathbf{1} + \mathbf{a}) + \mathbf{b}\big)$ | Saída não treinada é identicamente $\mathbf{0}$; estabiliza DiTs profundos | Inicialize em zero todas as portas de condicionamento e a camada final |

<!--en:0fbe1911-->
| **Escalonamento U-Net vs. DiT** | Hierarquia convolucional vs. tokens isotrópicos | U-Net vence até $\le 200\text{ GFLOP}$; DiT tem inclinação mais íngreme | Use U-Net em orçamentos pequenos; use DiT ao escalar computação |

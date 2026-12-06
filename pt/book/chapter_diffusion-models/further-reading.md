<!--en:7902ddfd-->
# Leitura Complementar

<!--en:243f93d1-->
Esta seção reúne monografias, tutoriais, implementações de referência e literatura primária que estendem os métodos desenvolvidos neste capítulo.

<!--en:21b2a03a-->
## Monografias, Cursos e Código

<!--en:08face5d-->
- [*The Principles of Diffusion Models*](https://arxiv.org/abs/2510.21890) :cite:`Lai.Song.Kim.ea.2025` deduz modelos de difusão pelas vias variacional, baseada em escore e baseada em fluxo, mostrando onde elas se encontram.

<!--en:7dd3f191-->
- As [notas, aulas e laboratórios](https://diffusion.csail.mit.edu/) do curso 6.S184 do MIT :cite:`Holderrieth.Erives.2025` cobrem flow matching, transformers de difusão latente e difusão discreta.

<!--en:7224b94e-->
- [*Diffusion Meets Flow Matching*](https://diffusionflow.github.io/) :cite:`Gao.Hoogeboom.Heek.ea.2024` ilustra com figuras interativas que o DDIM e o amostrador de Euler para flow matching são equivalentes sob um reescalonamento de cronograma.

<!--en:94286aad-->
- O [*Flow Matching Guide and Code*](https://arxiv.org/abs/2412.06264) :cite:`Lipman.Havasi.Holderrieth.ea.2024` e sua [biblioteca](https://github.com/facebookresearch/flow_matching) fornecem demonstrações completas e código de referência para a :numref:`sec_diffusion-gaussian-paths`.

<!--en:ecb3c42c-->
- [*Step-by-Step Diffusion*](https://arxiv.org/abs/2406.08929) :cite:`Nakkiran.Bradley.Zhou.ea.2025` deduz amostradores determinísticos e estocásticos (:numref:`sec_diffusion-integration` e :numref:`sec_diffusion-samplers`) a partir de probabilidade elementar, sem cálculo estocástico.

<!--en:292b57c7-->
- O [blog](https://sander.ai/) de Sander Dieleman examina remoção de ruído no espaço de frequências :cite:`Dieleman.2024`, representações latentes :cite:`Dieleman.2025`, mapas de fluxo :cite:`Dieleman.2026` e difusão contínua versus discreta para linguagem :cite:`Dieleman.2026b`.

<!--en:f4863c1d-->
- Implementações de referência incluem o [repositório oficial do DDPM](https://github.com/hojonathanho/diffusion) :cite:`ho2020denoising`, o [repositório Score SDE](https://github.com/yang-song/score_sde_pytorch) :cite:`song2021score` e o [repositório MDLM](https://github.com/kuleshov-group/mdlm) :cite:`Sahoo.Arriola.Schiff.ea.2024`.

<!--en:c50e15d7-->
- O [curso *Deep Generative Models*](https://kuleshov-group.github.io/dgm-website/) :cite:`Kuleshov.2023`, o [tutorial baseado em escore](https://yang-song.net/blog/2021/score/) de Yang Song :cite:`Song.2021`, [*What Are Diffusion Models?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) de Lilian Weng :cite:`Weng.2021` e :citet:`Luo.2022` oferecem revisões acessíveis sobre score matching e difusão variacional.

<!--en:bad89039-->
Cinco artigos primários são particularmente fundamentais: :citet:`Karras.Aittala.Aila.ea.2022` (EDM) desacoplam o amostrador, o pré-condicionamento e o cronograma de ruído; :citet:`Esser.Kulal.Blattmann.ea.2024` (Stable Diffusion 3) combinam fluxo retificado com transformers de difusão multimodais; :citet:`Lu.Zhou.Bao.ea.2025` (DPM-Solver++) analisam solucionadores de alta ordem sob orientação; :citet:`Lu.Song.2025` (sCM) estabilizam modelos de consistência em tempo contínuo em larga escala; e :citet:`Sahoo.Arriola.Schiff.ea.2024` (MDLM) apresentam uma formulação limpa da difusão discreta mascarada. Tópicos vizinhos aparecem na :numref:`sec_gan-further-reading` (destilação adversária e por correspondência de distribuições, avaliação por FID) e na :numref:`sec_mdl-dynamics-further-reading` (integradores exponenciais, limites de erro de escore e pontes de Schrödinger).

<!--en:0bde3a80-->
## Modelos Baseados em Energia e Score Matching

<!--en:358d6d8c-->
**Treinamento de modelos baseados em energia.** :citet:`Song.Kingma.2021` revisam o treinamento por máxima verossimilhança para densidades não normalizadas. A divergência contrastiva inicializa cadeias curtas de MCMC nos dados :cite:`Hinton.2002`, o que impede a mistura entre modas separadas (:numref:`sec_diffusion-denoising`), ao passo que a divergência contrastiva persistente mantém os estados das cadeias ao longo das atualizações de parâmetros :cite:`Tieleman.2008,Du.Mordatch.2019`.

<!--en:2edb1f15-->
**Estimação contrastiva de ruído.** Em vez de eliminar a constante de normalização por diferenciação, :citet:`Gutmann.Hyvarinen.2012` a tratam como um parâmetro aprendível e treinam o modelo via regressão logística contra uma distribuição de ruído conhecida.

<!--en:49172c91-->
**Limites do score matching.** A cegueira da divergência de Fisher aos pesos das modas separadas por vales de baixa densidade (:numref:`sec_diffusion-denoising`) é analisada por :citet:`Wenliang.Kanagawa.2020`, e :citet:`Koehler.Heckett.Risteski.2022` limitam a eficiência estatística do score matching por meio de constantes isoperimétricas.

<!--en:843ff3c7-->
**Heurísticas para escadas de ruído.** :citet:`Song.Ermon.2020` propuseram quatro regras práticas para escadas geométricas de ruído (:numref:`sec_diffusion-gaussian-paths`): igualar a escala máxima de ruído à maior distância par a par no conjunto de treinamento, escolher níveis adjacentes próximos o suficiente para que cascas de alta probabilidade se sobreponham (Exercício :exref:`ex_gaussian-paths-ladder-spacing` da :numref:`sec_diffusion-gaussian-paths`), ajustar o tamanho de passo de Langevin e aplicar uma média móvel exponencial aos pesos.

<!--en:43c71512-->
**Bayes empírico.** A fórmula de Tweedie originou-se na estimação de Bayes empírico :cite:`Robbins.1956`, e :citet:`Efron.2011` popularizou seu uso para corrigir viés de seleção em estimação de alta dimensão.

<!--en:6b534ab1-->
## Redes para Imagens e Orientação

<!--en:f06c3c9d-->
**Arquiteturas U-Net em larga escala.** :citet:`Dhariwal.Nichol.2021` (ADM) ampliaram a U-Net do DDPM com atenção em múltiplas resoluções, reamostragem residual e normalização em grupo adaptativa. :citet:`Karras.Aittala.Lehtinen.ea.2024` (EDM2) reprojetaram a U-Net para preservar as magnitudes das ativações e dos pesos e introduziram reconstrução de EMA pós-treinamento a partir de pontos de salvamento periódicos.

<!--en:6f1d843b-->
**Orientação sem saturação.** Grandes escalas de orientação podem saturar as intensidades dos pixels (Exercício :exref:`ex_image-diffusion-thresholding` da :numref:`sec_diffusion-images`). :citet:`Sadat.Hilliges.Weber.2025` decompõem a atualização de orientação em componentes paralela e ortogonal à previsão condicional, amortecendo a componente paralela para evitar a saturação.

<!--en:8ecba538-->
**Condicionamento espacial.** O ControlNet :cite:`Zhang.Rao.Agrawala.2023` condiciona um modelo texto-para-imagem pré-treinado em mapas espaciais (bordas, profundidade, pose) usando uma cópia treinável do codificador conectada por camadas inicializadas com zeros.

<!--en:d3bea0c1-->
## Avaliação, Memorização e Generalização

<!--en:a8fd78b6-->
**Alinhamento ao prompt.** Como a distância de Fréchet mede similaridade entre distribuições em vez de aderência ao prompt, o CLIPScore :cite:`Hessel.Holtzman.Forbes.ea.2021` mede a similaridade imagem-legenda em um embedding conjunto, enquanto o GenEval :cite:`Ghosh.Hajishirzi.Schmidt.2023` verifica contagens, posições e atributos de objetos com um detector de objetos.

<!--en:26873971-->
**Memorização.** :citet:`Carlini.Hayes.Nasr.ea.2023` extraem quase-duplicatas de imagens de treinamento a partir de grandes modelos texto-para-imagem, e :citet:`Biroli.Bonnaire.deBortoli.ea.2024` identificam regimes dinâmicos distintos no processo reverso que correspondem ao comprometimento de classe (especiação) e à memorização de pontos de treinamento (colapso).

<!--en:f95f5085-->
**Generalização de removedores de ruído.** Embora o minimizador empírico exato da função objetivo de remoção de ruído memorize um conjunto de treinamento finito, :citet:`Bertrand.Gagneux.Massias.ea.2025` mostram que o ruído nos alvos, por si só, não explica a generalização. Removedores de ruído treinados em subconjuntos disjuntos aprendem campos de escore quase idênticos :cite:`Kadkhodaie.Guth.Simoncelli.ea.2024`, governados em grande parte pela localidade convolucional e pela equivariância :cite:`Kamb.Ganguli.2025`; consulte :citet:`Massias.Bertrand.2026` para uma revisão.

<!--en:d29b7e35-->
## Amostradores, Edição e Problemas Inversos

<!--en:f945cc79-->
**Solucionadores para amostragem orientada.** Grandes escalas de orientação desestabilizam solucionadores de previsão de ruído de alta ordem (Exercício :exref:`ex_samplers-dpm-solver` da :numref:`sec_diffusion-samplers`). O DPM-Solver++ :cite:`Lu.Zhou.Bao.ea.2025` parametriza, em vez disso, atualizações de múltiplos passos em termos da estimativa da imagem limpa, e o UniPC :cite:`Zhao.Bai.Rao.ea.2023` acrescenta um passo corretor sem custo computacional adicional.

<!--en:278a52df-->
**Estocasticidade em solucionadores de EDO.** :citet:`Karras.Aittala.Aila.ea.2022` injetam uma pequena quantidade de ruído antes de cada passo de Heun, enquanto a amostragem Restart :cite:`Xu.Deng.Cheng.ea.2023` alterna integração determinística da EDO com saltos maiores de ruído direto para contrair o erro de discretização acumulado.

<!--en:c02f2f27-->
**Inversão exata.** Como a inversão via DDIM (:numref:`sec_diffusion-samplers`) acumula erro de discretização sob orientação livre de classificador, a inversão de texto nulo :cite:`Mokady.Hertz.Aberman.ea.2023` otimiza o embedding incondicional em torno de uma trajetória não orientada, enquanto o EDICT :cite:`Wallace.Gokul.Naik.2023` utiliza transformações afins acopladas para obter invertibilidade exata.

<!--en:d5ace9b1-->
**Problemas inversos sem retreinamento.** Para problemas inversos lineares, como remoção de desfoque ou super-resolução, o Diffusion Posterior Sampling (DPS) :cite:`Chung.Kim.Mccann.ea.2023` aproxima o gradiente da verossimilhança da medição na média a posteriori $\hat{\mathbf{x}}_0(\mathbf{x}_t)$, e o DDRM :cite:`Kawar.Elad.Ermon.ea.2022` opera no domínio espectral do operador de medição.

<!--en:01e8f000-->
## Cronogramas, Ponderação e Verossimilhança

<!--en:d3bf9c07-->
**Variâncias reversas aprendidas.** Ao lado do cronograma cosseno (:numref:`sec_diffusion-gaussian-paths`), :citet:`Nichol.Dhariwal.2021` parametrizam a variância reversa como uma interpolação aprendida entre $\tilde\beta_k$ e $\beta_k$, treinada no limite variacional.

<!--en:ad9f0f6f-->
**Ponderação Min-SNR.** :citet:`Hang.Gu.Li.ea.2023` ponderam o erro quadrático da imagem limpa por $\min(\mathrm{SNR}_t, \gamma)$ (o que equivale a ponderar o erro de ruído por $\min(1, \gamma e^{-\lambda})$), evitando que passos de baixo ruído dominem as atualizações de gradiente.

<!--en:189c8f12-->
**Otimização de verossimilhança.** Modelos de difusão variacionais (VDM) :cite:`Kingma.Salimans.Poole.ea.2021` otimizam o cronograma de ruído para minimizar a variância do estimador do ELBO; :citet:`Song.Durkan.Murray.ea.2021` deduzem o cronograma de ponderação por verossimilhança para score matching em tempo contínuo; e :citet:`Zheng.Lu.Chen.ea.2023` aprimoram o treinamento e a avaliação de verossimilhança exata para a EDO de fluxo de probabilidade.

<!--en:6e0a285c-->
## Espaços Latentes, Texto e Vídeo

<!--en:2b27eb53-->
**Condicionamento por texto.** Grandes modelos texto-para-imagem condicionam em codificadores de texto congelados como CLIP :cite:`radford2021learning` ou T5 :cite:`raffel2020exploring` via atenção cruzada (:numref:`sec_diffusion-latent`) ou autoatenção conjunta imagem-texto :cite:`Esser.Kulal.Blattmann.ea.2024`; :citet:`saharia2022photorealistic` mostraram que escalar o codificador de texto melhora o alinhamento ao prompt mais do que escalar a U-Net.

<!--en:e46427f5-->
**Alinhamento de representações e autoencoders.** O REPA :cite:`Yu.Kwak.Jang.ea.2025` acelera o treinamento de DiTs latentes alinhando estados ocultos intermediários com um codificador visual pré-treinado. Os Deep Compression Autoencoders (DC-AE) :cite:`Chen.Cai.Chen.ea.2025` ampliam a subamostragem espacial além de $8\times$, enquanto autoencoders de representação :cite:`Zheng.Ma.Tong.ea.2026` combinam um codificador semântico congelado (como o DINO) com um decodificador aprendido.

<!--en:f2481849-->
**Geração de vídeo.** Modelos de difusão de vídeo aplicam autoencoders espaço-temporais 3D e atenção fatorada ou conjunta sobre o espaço e o tempo :cite:`Ho.Salimans.Gritsenko.ea.2022,Blattmann.Dockhorn.Kulal.ea.2023,Polyak.Zohar.Brown.ea.2024`.

<!--en:0456db4f-->
## Geração em Poucos Passos

<!--en:90de5be8-->
**Destilação progressiva e de orientação.** A destilação progressiva :cite:`Salimans.Ho.2022` reduz iterativamente pela metade o número de passos de um professor e introduziu a previsão de $\mathbf{v}$ para estabilidade numérica sob baixa SNR. :citet:`Meng.Rombach.Gao.ea.2023` destilam a orientação livre de classificador em uma única passagem direta condicionada na escala de orientação $\gamma$.

<!--en:510cb2e1-->
**Consistência e mapas de fluxo em larga escala.** O treinamento de consistência aprimorado (iCT) :cite:`Song.Dhariwal.2024` dispensa o professor em tempo discreto, enquanto o sCM :cite:`Lu.Song.2025` estabiliza o treinamento de consistência em tempo contínuo na escala do ImageNet usando caminhos trigonométricos e normalização de tangentes. O MeanFlow aprimorado :cite:`Geng.Lu.Wu.ea.2026` regride diretamente sobre velocidades instantâneas, e :citet:`Boffi.Albergo.VandenEijnden.2025` analisam a autodestilação através de identidades euleriana, lagrangiana e composicional para mapas de fluxo.

<!--en:cc839eee-->
## Difusão Discreta

<!--en:ccc7c374-->
**Kernels alternativos e remascaramento.** O flow matching discreto :cite:`Gat.Remez.Shaul.ea.2024` formula a geração discreta por meio de caminhos de probabilidade no simplex. Kernels de corrupção uniforme permitem revisar tokens em qualquer passo, e :citet:`Sahoo.Deschenaux.Gokaslan.ea.2025` conectam a difusão discreta uniforme à difusão gaussiana limiarizada. O ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025` introduz o remascaramento na difusão absorvente, e :citet:`Kim.Shah.Kontonis.ea.2025` demonstram o forte efeito do desmascaramento ordenado por confiança em tarefas de raciocínio como Sudoku.

<!--en:badadf1b-->
**Modelos de linguagem por difusão.** O LLaDA :cite:`Nie.Zhu.You.ea.2025` treina do zero um modelo de linguagem por difusão mascarada de 8B, enquanto o Dream :cite:`Ye.Xie.Zheng.ea.2025` parte de um ponto de salvamento autorregressivo. A difusão em blocos :cite:`Arriola.Gokaslan.Chiu.ea.2025` combina geração autorregressiva entre blocos com difusão paralela dentro de cada bloco, e o Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` adiciona reutilização de cache KV (:numref:`sec_kv-cache`). :citet:`Zheng.Chen.Mao.ea.2025` alertam que a amostragem Gumbel-max em precisão de 32 bits reduz artificialmente a temperatura de amostragem, fazendo a perplexidade gerativa reportada parecer melhor do que realmente é, ao custo da entropia das amostras.

<!--en:224e09cf-->
## Pós-Treinamento e Aplicações Além de Visão e Texto

<!--en:6f051c20-->
**Aprendizado por reforço e otimização de preferências.** O DDPO :cite:`Black.Janner.Du.ea.2024` e o Flow-GRPO :cite:`Liu.Liu.Liang.ea.2025` aplicam atualizações de gradiente de política (:numref:`sec_rl_sequences`) às transições reversas estocásticas de modelos de difusão e de fluxo. O Diffusion-DPO :cite:`Wallace.Dang.Rafailov.ea.2024` adapta a otimização direta de preferências substituindo a log-verossimilhança intratável do modelo pelo ELBO de difusão.

<!--en:aafea46a-->
**Áudio, robótica e proteínas.** O DiffWave :cite:`Kong.Ping.Huang.ea.2021` aplica difusão a formas de onda de áudio brutas. Políticas de difusão :cite:`Chi.Feng.Du.ea.2023` modelam trajetórias multimodais de ações robóticas condicionadas em observações visuais, evitando a falha de média entre modas típica da regressão direta de políticas por erro quadrático médio. Modelos multimodais de proteínas :cite:`Campbell.Yim.Barzilay.ea.2024` difundem conjuntamente coordenadas atômicas 3D contínuas e sequências discretas de aminoácidos.

<!--en:f75d086a-->
[Discussões](https://d2l.discourse.group/t/36894)

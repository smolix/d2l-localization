<!--en:7902ddfd-->
# Leitura Complementar

<!--en:34c6c7c0-->
Esta seção conecta os conceitos centrais do capítulo (estimação da razão de densidades, formulações por divergências, objetivos relativísticos, penalidades de gradiente e pós-treinamento adversário) à literatura mais ampla e às implementações de código aberto.

<!--en:2683e95e-->
## Pontos de Partida Recomendados e Bases de Código

<!--en:e2cac79e-->
1. **Convergência Local e Penalidades de Gradiente:** :citet:`Mescheder.Geiger.Nowozin.2018` provam o teorema de convergência local citado na :numref:`sec_gan_convergence`, mostrando que penalidades de gradiente centradas em zero ($R_1$ e $R_2$) estabilizam atualizações alternadas de gradiente perto do equilíbrio onde o recorte de pesos e as penalidades centradas em um (WGAN-GP) falham. Seu [GAN stability repository](https://github.com/LMescheder/GAN_stability) inclui implementações da Dirac-GAN e dos regularizadores $R_1$/$R_2$.

<!--en:16e9e296-->
2. **Baseline Modernizado de GAN (R3GAN):** :citet:`Huang.Gokaslan.Kuleshov.ea.2024` combinam a perda de pareamento relativístico com penalidades $R_1 + R_2$ e blocos convolucionais modernos, demonstrando que um objetivo bem regularizado elimina muitos dos estabilizadores arquiteturais ad hoc das GANs anteriores ([official R3GAN repository](https://github.com/brownvc/R3GAN)).

<!--en:971361fe-->
3. **Métricas de Avaliação (Precisão, Revocação, FID, KID):** :citet:`Kynkaanniemi.Karras.Laine.ea.2019` introduzem as métricas de precisão e revocação $k$-NN da :numref:`subsec_gan_precision_recall`, separando fidelidade amostral de cobertura de modas. O [StyleGAN3 repository](https://github.com/NVlabs/stylegan3) :cite:`Karras.Aittala.Laine.ea.2021` oferece implementações de referência em escala completa de FID, KID, precisão e revocação.

<!--en:fda0b759-->
4. **Destilação de Difusão Adversária:** o DMD2 :cite:`Yin.Gharbi.Park.ea.2024` combina destilação de escore por correspondência de distribuição com um discriminador treinado contra imagens reais, permitindo que um gerador estudante de um passo supere seu professor de difusão de múltiplos passos.

<!--en:e9b7586f-->
5. **Visualização Interativa e Revisões Históricas:** o [NIPS 2016 tutorial](https://arxiv.org/abs/1701.00160) :cite:`Goodfellow.2016` e o [ganhacks checklist](https://github.com/soumith/ganhacks) reúnem as primeiras heurísticas de treinamento de GANs, enquanto o [GAN Lab](https://poloclub.github.io/ganlab/) :cite:`Kahng.Thorat.Chau.ea.2018` visualiza no navegador a dinâmica 2D entre gerador e discriminador. Em um benchmark em larga escala, :citet:`Lucic.Kurach.Michalski.ea.2018` demonstram que muitos objetivos adversários (:numref:`sec_gan_objectives`) atingem FID comparável quando recebem o mesmo orçamento de ajuste de hiperparâmetros.

<!--en:9a32726f-->
## Objetivos e Dinâmica Minimax

<!--en:0ad069d1-->
- **Esquemas de Codificação em Least-Squares GAN (LSGAN):** a :numref:`sec_gan_objectives` mostrou que o discriminador de mínimos quadrados 0–1 avalia $\tfrac14 \chi^2(p \,\|\, m)$. :citet:`Mao.Li.Xie.ea.2017` analisam rótulos-alvo gerais $b$ (real), $a$ (falso) e $c$ (alvo do gerador), mostrando que no crítico ótimo o objetivo do gerador se reduz a $\tfrac14 (a + b - 2c)^2 + \tfrac14 (b - a)^2 \chi^2(p \,\|\, m)$ — um múltiplo positivo da mesma divergência $\chi^2$ para quaisquer $b \neq a$.

<!--en:66c091ce-->
- **Ativações de Saída para $f$-GANs:** para garantir que a saída $t$ do crítico pertença ao domínio em que a conjugada convexa $f^*(t)$ é finita (:numref:`sec_gan_objectives`), :citet:`Nowozin.Cseke.Tomioka.2016` aplicam ativações de saída específicas ao domínio $t(v)$ sobre a saída bruta da rede $v$: identidade para KL direta, $-e^{-v}$ para KL reversa ($t < 0$) e $\log 2 - \mathrm{softplus}(-v)$ para Jensen–Shannon ($t < \log 2$).

<!--en:5d940e57-->
- **Divergências Relativísticas Gerais:** :citet:`Jolicoeur-Martineau.2020` prova que o valor ótimo calibrado do objetivo de pareamento relativístico (:numref:`sec_gan_relativistic`) define uma divergência válida para qualquer função de retorno côncava $\ell$ que satisfaça $\ell(0) = 0$, $\ell'(0) \neq 0$ e $\sup_{t > 0} \ell(t) > 0$.

<!--en:83ff3113-->
- **Algoritmos de Otimização para Problemas Minimax Bilineares:** no problema bilinear $\min_\theta \max_\psi \theta\psi$, a descida de gradiente simultânea com passo $h$ amplifica a distância até a origem por $\sqrt{1 + h^2}$ a cada passo. O método de *extragradiente* :cite:`Korpelevich.1976` avalia o gradiente em um ponto de teste prospectivo, contraindo a distância por $\sqrt{1 - h^2 + h^4} < 1$ para $0 < h < 1$. A *descida de gradiente otimista* :cite:`Daskalakis.Ilyas.Syrgkanis.ea.2018` aproxima esse passo prospectivo usando o gradiente do passo anterior, e o momento negativo :cite:`Gidel.Askari-Hemmat.Pezeshki.ea.2019` estabiliza atualizações alternadas. Enquanto esses métodos modificam o otimizador, GANs de imagens em larga escala modificam o próprio objetivo por meio de penalidades de gradiente $R_1$/$R_2$ (:numref:`sec_gan_convergence`).

<!--en:6dbea5a1-->
## Discrepâncias Fixas versus Aprendidas

<!--en:cef17807-->
É possível treinar um gerador diretamente contra uma distância fixa de duas amostras sem uma rede crítica? Redes generativas de correspondência de momentos :cite:`Li.Swersky.Zemel.2015` minimizam a MMD com kernel fixo (:numref:`sec_gan_objectives`), a estimação implícita de máxima verossimilhança (IMLE) :cite:`Li.Malik.2018` associa cada exemplo real à amostra gerada mais próxima para evitar perda de modas, e geradores Sliced Wasserstein :cite:`Deshpande.Zhang.Schwing.2018` tiram a média de distâncias 1D de transporte ótimo ao longo de projeções aleatórias. Em imagens naturais, porém, kernels fixos no espaço de pixels e projeções aleatórias têm dificuldade em capturar diferenças perceptuais, o que motivou o aprendizado adversário de kernels na MMD-GAN :cite:`Li.Chang.Cheng.ea.2017,Binkowski.Sutherland.Arbel.ea.2018`.

<!--en:acd8039a-->
## Arquiteturas, Espaços de Características e Eficiência de Dados

<!--en:cff84a2d-->
- **Evolução Arquitetural (2015–2021):** entre a DCGAN :cite:`Radford.Metz.Chintala.2015` e a R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`, avanços arquiteturais trataram da estabilidade de treinamento e da síntese em alta resolução: crescimento progressivo :cite:`Karras.Aila.Laine.ea.2017`, normalização espectral e autoatenção na SAGAN e na BigGAN :cite:`Miyato.Kataoka.Koyama.ea.2018,Zhang.Goodfellow.Metaxas.ea.2019,Brock.Donahue.Simonyan.2019`, além da rede de mapeamento latente, da modulação/demodulação de estilo e da reamostragem livre de serrilhamento na família StyleGAN :cite:`Karras.Laine.Aila.2019,Karras.Laine.Aittala.ea.2020,Karras.Aittala.Laine.ea.2021`.

<!--en:65c9d879-->
- **Espaços de Características e Armadilhas das Métricas:** :citet:`Kynkaanniemi.Karras.Aittala.ea.2023` mostram que as características da Inception-v3 são fortemente moldadas pelas fronteiras de classe do ImageNet, ao passo que características autossupervisionadas do DINOv2 se alinham melhor a julgamentos perceptuais humanos :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Karras.Aittala.Kynkaanniemi.ea.2024`. Além disso, o redimensionamento de imagens com serrilhamento pode distorcer a FID :cite:`Parmar.Zhang.Zhu.2022`, e o viés de amostra finita da FID escala como $O(1/n)$ com inclinação dependente do modelo :cite:`Chong.Forsyth.2020`.

<!--en:4d1bda5c-->
- **Características Pré-Treinadas no Crítico:** a Projected GAN :cite:`Sauer.Chitta.Muller.ea.2021` e a StyleGAN-T :cite:`Sauer.Karras.Laine.ea.2023` aplicam cabeças discriminadoras leves sobre backbones visuais pré-treinados congelados, acelerando a convergência; ao fazer isso, a avaliação deve sempre empregar um extrator de características independente.

<!--en:caecb887-->
- **Amortizando Penalidades de Gradiente:** como $R_1$ e $R_2$ exigem retropropagação de segunda ordem através do crítico, a StyleGAN2 avalia a penalidade apenas uma vez a cada 16 minilotes (*regularização preguiçosa*, :citet:`Karras.Laine.Aittala.ea.2020`), enquanto o pós-treinamento de grandes modelos de difusão de vídeo aproxima $R_1$ por diferenças finitas sob pequenas perturbações gaussianas na entrada :cite:`Lin.Xia.Ren.ea.2025`.

<!--en:42142a37-->
- **Aumento de Dados Sem Vazamento:** em conjuntos de dados pequenos, os críticos memorizam rapidamente as imagens de treinamento (:numref:`sec_dcgan`). O aumento adaptativo do discriminador (ADA) :cite:`Karras.Aittala.Hellsten.ea.2020` e o DiffAugment :cite:`Zhao.Liu.Lin.ea.2020` aplicam transformações invertíveis *sem vazamento* tanto às imagens reais quanto às geradas dentro do caminho do gradiente, evitando o sobreajuste do crítico sem corromper a distribuição-alvo.

<!--en:84f41cf8-->
## Condicionamento, Tradução e Sistemas Híbridos Modernos

<!--en:2a5e6f9e-->
- **Camadas de Modulação de Características:** a modulação afim por canal $a(c) \odot h + b(c)$ na :numref:`sec_gan_conditional` aparece como normalização em lote condicional :cite:`De-Vries.Strub.Mary.ea.2017`, FiLM :cite:`Perez.Strub.De-Vries.ea.2018`, normalização adaptativa de instância (AdaIN) para transferência de estilo :cite:`Huang.Belongie.2017` e SPADE espacialmente variável para síntese semântica de imagens :cite:`Park.Liu.Wang.ea.2019`.

<!--en:d13d9eec-->
- **Tradução de Imagem para Imagem Pareada e Não Pareada:** o pix2pix :cite:`Isola.Zhu.Zhou.ea.2017` combina um gerador U-Net com um discriminador em nível de patch (PatchGAN) para tornar nítidas reconstruções $L_1$. A CycleGAN :cite:`Zhu.Park.Isola.ea.2017` estende a tradução a domínios não pareados impondo consistência de ciclo ($F(G(x)) \approx x$), embora mapas consistentes em ciclo possam esconder informação da origem em perturbações esteganográficas de alta frequência quando os domínios diferem em entropia :cite:`Chu.Zhmoginov.Sandler.2017`.

<!--en:900beb96-->
- **Tokenizadores, Destilação em Poucos Passos e Vocoders:** em tokenizadores visuais (VQGAN, ViTok), perdas adversárias no decodificador trocam PSNR pixel a pixel por qualidade perceptual de reconstrução :cite:`Esser.Rombach.Ommer.2021,Hansen-Estruch.Yan.Chung.ea.2025,Hansen-Estruch.Chen.Ramanujan.ea.2026`. Na destilação de difusão, o LADD :cite:`Sauer.Boesel.Dockhorn.ea.2024` (usado no FLUX.1-schnell, :citet:`BlackForestLabs.2024`) e o SDXL-Lightning :cite:`Lin.Wang.Yang.2024` aplicam discriminadores diretamente no espaço latente ou em patches, enquanto o MeanFlow :cite:`Geng.Deng.Bai.ea.2025` e os modelos de consistência em tempo contínuo :cite:`Lu.Song.2025` exploram objetivos de regressão em poucos passos sem crítico. Na síntese de fala, o RAF :cite:`Lee.Choi.2026` aprimora o BigVGAN :cite:`Lee.Ping.Ginsburg.ea.2023` com o objetivo de pareamento relativístico da :numref:`sec_gan_relativistic`.

<!--en:d598dcf4-->
- **Modelos de Verossimilhança como Críticos Implícitos (DDO):** a otimização discriminativa direta :cite:`Zheng.Chen.Chen.ea.2025` faz o ajuste fino de um modelo de verossimilhança ou de difusão $q_\theta$ contra uma cópia de referência congelada $q_{\textrm{ref}}$ parametrizando o próprio crítico como a razão de log-verossimilhanças $D_\theta(x) = \beta \log(q_\theta(x) / q_{\textrm{ref}}(x))$, eliminando uma rede discriminadora separada (Exercício :exref:`ex_adversarial-losses-ddo-plays-log-loss`).

<!--en:78ea4de4-->
[Discussões](https://d2l.discourse.group/t/36874)

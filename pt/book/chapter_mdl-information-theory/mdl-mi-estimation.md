<!--en:b9c1626a-->
# Estimando a Informação Mútua

<!--en:0ace983f-->
Toda informação mútua que calculamos até agora veio de uma densidade conjunta em forma fechada. Na prática, os dados nunca vêm acompanhados de uma densidade. Em vez disso, recebemos uma coleção de pares, como frases faladas com suas transcrições ou consultas de busca com os documentos que as responderam, e apenas a partir dessas amostras queremos quantificar o quanto um elemento do par revela sobre o outro. O aprendizado de representações leva isso um passo adiante: treina modelos para tornar grande essa informação compartilhada, transformando a própria estimativa em um objetivo de treinamento.

<!--en:a1a90e6b-->
Uma perda contrastiva conhecida torna o desafio concreto. Sistemas como SimCLR e CLIP treinam em *visões* pareadas de um mesmo exemplo, como dois recortes aleatórios de uma fotografia ou uma imagem pareada com sua legenda. Dada uma visão, o modelo aprende a identificar seu verdadeiro par entre um lote de candidatos, digamos $128$ deles, minimizando uma perda de entropia cruzada conhecida como perda InfoNCE. Artigos frequentemente subtraem essa perda de $\ln 128 = 4.85$ e reportam a diferença como a informação mútua entre as duas visões. Contudo, essa diferença jamais pode exceder $4.85$ nats, não importa quanta informação as visões de fato compartilhem: um modelo que acerta o par correto todas as vezes provou apenas que sabe distinguir $128$ candidatos. Como tanto treinamos modelos com tais grandezas quanto as interpretamos como medições, precisamos distinguir uma medição genuína de um limite inferior e separar a folga de um limite do erro de um modelo aprendido.

<!--en:6779c040-->
Há duas maneiras principais de estimar a informação mútua a partir de amostras. A abordagem direta conta amostras, seja dentro de intervalos de um histograma, seja em regiões de vizinhos mais próximos; ela funciona bem para pequenas quantidades de informação entre variáveis de baixa dimensão, mas falha para vetores. A segunda abordagem substitui as densidades desconhecidas por um modelo aprendido, construído de modo que a esperança resultante seja um limite inferior para $I(X; Y)$, e em seguida maximiza esse limite. Dois resultados ancoram o restante desta seção: o limite fundamental sobre o que qualquer estimador pode garantir sem hipóteses distribucionais (:numref:`subsec_mdl-mi-distribution-free`) e o limite variacional por trás da perda InfoNCE, acompanhado de seu teto logarítmico (:numref:`sec_mdl-infonce`).

<!--en:c6e8ed9c-->
## Um Par com Informação Conhecida

<!--en:4c163f0c-->
Para avaliar um estimador de forma justa, precisamos de uma referência cuja informação mútua exata já conheçamos. Ao longo desta seção, usamos o par gaussiano bivariado padrão da :numref:`subsec_mdl-mi-gaussian` com correlação $\rho$, que compartilha

<!--en:e6dcafb0-->
nats: $0.83$ nats em $\rho = 0.9$ e $1.96$ nats em $\rho = 0.99$. Todos os logaritmos nesta seção são naturais.

<!--en:77ddf4be-->
Os limites variacionais que deduziremos apoiam-se na *informação mútua pontual* (:numref:`subsec_mdl-pmi`), $\textrm{pmi}(x, y) = \log \frac{p(x, y)}{p(x)\,p(y)}$, que mede quão mais provável um par específico $(x, y)$ é sob a distribuição conjunta do que sob independência. Para o nosso par gaussiano padrão, a pmi é uma simples função quadrática:

<!--en:8d2cdde1-->
Duas identidades decorrem de imediato dessa definição. Primeiro, tomar a média de $\textrm{pmi}(x, y)$ sobre pares sorteados da distribuição conjunta fornece $I(X; Y)$. Segundo, tomar a média de sua exponencial $e^{\textrm{pmi}(x, y)}$ sobre sorteios *independentes* de $x$ e $y$ fornece $1$, pois $p(x)\,p(y)\,e^{\textrm{pmi}(x, y)} = p(x, y)$ tem integral igual a $1$. Verifiquemos ambas as identidades em amostras. Para a segunda identidade, quebramos a dependência pareando cada $x$ com o $y$ da amostra seguinte no array. Chamamos esses pares de *pares desemparelhados*; cada um é um sorteio independente de $P_X \otimes P_Y$, e reutilizaremos esse truque simples sempre que um limite exigir pares independentes.

<!--en:c80783c2-->
Ambas as médias amostrais coincidem com seus valores teóricos a menos de cerca de $0.01$. Todo limite variacional nesta seção baseia-se nessas duas identidades, e é a segunda que causará quase todas as nossas dificuldades estatísticas. Em $\rho = 0.9$, $e^{\textrm{pmi}}$ é bem-comportada: sua variância sobre pares independentes é $e^{2I} - 1$ (Exercício :exref:`ex_mdl-mi-estimation-heavy-tails`), que vale apenas $4.3$ aqui. Em $I = 6$, porém, essa variância explode para $160{,}000$, deixando a mesma média de $200{,}000$ amostras incerta em cerca de $0.9$.

<!--en:aa1c96a6-->
## Estimação Não Paramétrica

<!--en:111673c8-->
A maneira mais direta de estimar uma distribuição de probabilidade a partir de dados é contar quantas amostras caem em cada região do espaço. A escolha central de projeto é como definir essas regiões. Começamos pela escolha mais simples: uma grade fixa.

<!--en:0ffd3d7a-->
### Histogramas

<!--en:77f76b15-->
O estimador por histograma particiona o intervalo de cada variável em $b$ subintervalos de mesma largura, conta quantas amostras caem em cada uma das $b \times b$ células e substitui as frequências empíricas resultantes na fórmula discreta da informação mútua. Apesar de sua simplicidade, esse estimador sofre de dois vieses concorrentes que puxam em direções opostas.

<!--en:ef3cbfa1-->
O primeiro viés puxa a estimativa *para baixo*. Substituir um valor contínuo pelo índice de seu intervalo aplica uma função determinística a $X$ e, pela desigualdade de processamento de dados (:numref:`subsec_mdl-dpi`), qualquer função de $X$ compartilha no máximo tanta informação com $Y$ quanto o próprio $X$. Agrupar em intervalos, portanto, só pode destruir informação, e a perda é severa sempre que a dependência for mais estreita do que um intervalo. Em $\rho = 0.99$, por exemplo, o desvio padrão condicional de $y$ dado $x$ é $\sqrt{1 - \rho^2} = 0.14$. Dividir uma amostra que abrange cerca de $[-4.5, 4.5]$ em $10$ intervalos produz células de largura $0.9$, mais de seis vezes mais largas do que a dispersão condicional.

<!--en:f061c66c-->
O segundo viés puxa a estimativa *para cima*. A estimativa por substituição direta é a divergência KL entre a tabela conjunta empírica e o produto de suas marginais de linha e de coluna. Ela é, portanto, sempre não negativa e só se anula se a tabela fatorar de modo exato. Mesmo quando $X$ e $Y$ são completamente independentes, flutuações aleatórias de amostragem impedem a fatoração exata, fazendo o ruído disfarçar-se de dependência. Quanto menos amostras houver em cada célula, pior torna-se esse viés positivo.

<!--en:4f6eff78-->
Além desses dois erros, um histograma possui um teto rígido. Sua estimativa não pode exceder a entropia da versão discretizada de $X$, e $b$ intervalos comportam no máximo $\log b$ nats: apenas $2.30$ nats para dez intervalos, não importa quão fortemente $X$ e $Y$ estejam ligados. Encontraremos uma versão desse teto em todos os estimadores desta seção: nenhum método pode reportar mais informação do que o logaritmo do número de estados que é capaz de distinguir.

<!--en:d168df66-->
Implementemos esse estimador como `binned_mi` e o testemos em $200{,}000$ amostras de quatro distribuições usando $b = 10$, $40$ e $160$: um par independente, o par gaussiano em $\rho = 0.9$ e $\rho = 0.99$, e o par parabólico $Y = X^2 + 0.3\,\epsilon$ da :numref:`sec_mdl-mi-nonlinear-correlation`, que tem correlação linear nula mas compartilha $1.141$ nats.

<!--en:f1c6851c-->
Ambos os vieses aparecem com clareza na tabela. Com $b = 10$, todos os pares dependentes ficam abaixo do valor real: cerca de $0.6$ em vez de $0.83$ nats em $\rho = 0.9$, e apenas cerca de metade do valor verdadeiro em $\rho = 0.99$ e na parábola. Com $b = 160$, o par independente recebe alguns centésimos de nat, e o par em $\rho = 0.9$ chega de fato a ultrapassar seu valor verdadeiro, algo que uma discretização grosseira isolada jamais causaria. Em $\rho = 0.99$ com $b = 160$, a estimativa fica a cerca de $0.01$ da verdade, mas apenas graças a um cancelamento fortuito de erros opostos; a linha logo acima mostra a mesma grade superestimando o valor. Quando o valor verdadeiro é desconhecido, nada na tabela indica em qual coluna confiar.

<!--en:5b2eec4f-->
Uma terceira fraqueza é a sensibilidade às coordenadas. Aplicar uma transformação invertível a qualquer uma das variáveis mantém a informação mútua inalterada (:numref:`sec_mdl-mi-nonlinear-correlation`), mas distorce uma grade de largura fixa. Suponha que substituamos $x$ por $x^3$ no par gaussiano em $\rho = 0.9$. O maior entre $200{,}000$ sorteios normais padrão fica em torno de $\pm 4.5$, de modo que $x^3$ abrange aproximadamente $\pm 90$. Cada um dos $40$ intervalos de mesma largura passa então a ter largura em torno de $4.5$, comprimindo cerca de nove em cada dez amostras nos dois ou três intervalos próximos de zero. Uma solução limpa é discretizar os *postos* (ranks), isto é, a posição de cada valor na amostra ordenada. Qualquer aplicação estritamente crescente preserva os postos, e todo intervalo de postos contém automaticamente o mesmo número de amostras.

<!--en:e15191d0-->
Embora a informação mútua verdadeira continue sendo $0.830$ nats, elevar $x$ ao cubo derruba a correlação linear de $0.90$ para cerca de $0.7$ e reduz drasticamente a estimativa do histograma bruto para algo entre $0.3$ e $0.5$ nats (com o valor exato dependendo dos poucos sorteios extremos que definem a amplitude dos intervalos). Agrupar pelos postos, em contrapartida, fornece exatamente a mesma estimativa para $x$ e $x^3$, dígito por dígito, permanecendo a menos de $0.02$ nats da verdade.

<!--en:34cd3a71-->
Os postos resolvem o problema das coordenadas, mas nada salva os histogramas em alta dimensão. Um par de vetores de cinco dimensões exige uma grade de dez dimensões; colocar apenas dez intervalos ao longo de cada eixo cria $10^{10}$ células, quase todas vazias para qualquer tamanho de amostra realista. Para lidar com vetores, um estimador precisa deixar os próprios dados definirem a resolução, usando regiões pequenas onde as amostras são densas e regiões maiores onde são esparsas.

<!--en:c4a1534a-->
### O Estimador KSG

<!--en:8408982f-->
O estimador de :citet:`Kraskov.Stogbauer.Grassberger.2004`, conhecido como KSG, substitui células fixas de histograma por regiões adaptativas de vizinhos mais próximos em torno de cada ponto de dados. É a ferramenta não paramétrica padrão para pares de variáveis de baixa dimensão. (Esta subseção e a próxima podem ser puladas em uma primeira leitura.)

<!--en:1c50fbb2-->
O KSG mede distâncias usando a maior diferença entre coordenadas (a distância de Chebyshev, ou $\ell_\infty$), de modo que uma bola de raio $r$ é um quadrado em duas dimensões e um hipercubo em dimensões maiores. Em torno de cada ponto amostral $i$, traçamos a menor caixa no espaço conjunto $(x, y)$ que alcança seu $m$-ésimo vizinho mais próximo e denotamos por $r_i$ a meia-largura dessa caixa. Por construção, essa caixa contém uma fração $m/n$ das $n$ amostras, fornecendo uma estimativa local da massa de probabilidade conjunta perto de $(x_i, y_i)$.

<!--en:2b1e5db2-->
Em seguida, medimos as duas probabilidades marginais exatamente na mesma escala $r_i$. Seja $n_x^{(i)}$ o número de outras amostras que caem estritamente dentro da faixa vertical $|x - x_i| < r_i$, e seja $n_y^{(i)}$ o número das que caem estritamente dentro da faixa horizontal $|y - y_i| < r_i$. Compartilhar a meia-largura $r_i$ é o que permite que contagens brutas façam o papel de densidades de probabilidade: se as densidades forem aproximadamente constantes na caixa, a caixa conterá massa de probabilidade em torno de $p(x_i, y_i)\,(2r_i)^2$, enquanto as duas faixas conterão cerca de $p(x_i)\,2r_i$ e $p(y_i)\,2r_i$. Quando dividimos a fração da caixa pelo produto das frações das duas faixas, os fatores geométricos $2r_i$ se cancelam. Tomar o logaritmo produz uma estimativa local da informação mútua pontual calculada puramente por contagem. A :numref:`fig_mdl-ksg-box` ilustra essas três contagens em um único ponto.

<!--en:f3bf2455-->
![A contagem do KSG em um ponto amostral $i$ (a estrela), com $m = 3$. A caixa de meia-largura $r_i$ alcança o terceiro vizinho mais próximo no plano conjunto (o anel em sua borda esquerda, que está na faixa horizontal e conta apenas para $n_y^{(i)}$), enquanto dois vizinhos ficam estritamente no interior. A faixa vertical de mesma meia-largura contém $n_x^{(i)}$ outras amostras e a faixa horizontal contém $n_y^{(i)}$ (pontos azuis e verdes pertencem a apenas uma faixa). Cada parcela do estimador vale aproximadamente $\log\frac{m/n}{(n_x/n)(n_y/n)}$, uma informação mútua pontual calculada a partir de contagens.](../img/mdl-it-ksg-box.svg)

<!--en:2c7c3f99-->
Tomar a média dessas razões logarítmicas locais sobre todos os $n$ pontos estima $I(X; Y)$, com uma correção para amostras finitas. O logaritmo de uma contagem pequena é uma estimativa viesada de um logaritmo de probabilidade: para a caixa que alcança o $m$-ésimo entre $n - 1$ vizinhos, o logaritmo esperado da massa de probabilidade é $\mathbb{E}[\log p] = \psi(m) - \psi(n)$ em vez de $\log(m/n)$, em que $\psi = (\log \Gamma)'$ é a função digama (omitimos a dedução). Substituir os logaritmos por $\psi$ fornece o estimador KSG:

<!--en:9cf5b418-->
Como $\psi(j) \approx \log j$ para $j$ grande, cada parcela vale aproximadamente $\log\frac{m\,n}{n_x^{(i)}\, n_y^{(i)}}$, coincidindo com a razão logarítmica local entre a fração da caixa e o produto das frações das faixas. O $+1$ dentro dos termos das faixas os alinha com a caixa: $\psi(m)$ corresponde a uma caixa cuja fronteira passa por seu $m$-ésimo vizinho, de modo que uma faixa contendo $n_x^{(i)}$ pontos estritamente em seu interior é tratada como se sua fronteira passasse pelo $(n_x^{(i)} + 1)$-ésimo ponto. Ambas as contagens nas faixas usam desigualdades estritas e excluem o próprio ponto $i$, portanto um vizinho situado exatamente sobre a fronteira de uma faixa não é contado. Como cada raio $r_i$ adapta-se automaticamente à densidade amostral local, não há largura de intervalo nem largura de banda de kernel para ajustar.

<!--en:01189a36-->
Podemos calcular todas as contagens de vizinhos de uma só vez a partir das matrizes $n \times n$ de distâncias de Chebyshev em $x$ e em $y$ usando `cdist`, tomando o máximo elemento a elemento para a distância conjunta.

<!--en:8cec3862-->
Como cada parcela na :eqref:`eq_mdl-ksg` depende exclusivamente de contagens de vizinhos, a própria contagem impõe um teto rígido ao que o KSG pode reportar.

<!--en:33689d70-->
**Proposição (teto de tamanho amostral do KSG).** *Para qualquer amostra de $n$ pontos na qual não existam duas distâncias conjuntas iguais a partir de um mesmo ponto,*

<!--en:fbaff4ae-->
*com igualdade quando $Y = X$.*

<!--en:3d497165-->
**Demonstração.** Sem empates de distância, exatamente $m - 1$ amostras ficam estritamente mais próximas do ponto $i$ do que seu $m$-ésimo vizinho. Como a distância conjunta de Chebyshev é a maior entre as duas distâncias por coordenada, cada um desses $m - 1$ pontos satisfaz tanto $|x_j - x_i| < r_i$ quanto $|y_j - y_i| < r_i$, pertencendo assim a ambas as faixas: $n_x^{(i)} \geq m - 1$ e $n_y^{(i)} \geq m - 1$. Como $\psi$ é estritamente crescente, cada parcela vale no máximo $\psi(m) + \psi(n) - 2\psi(m) = \psi(n) - \psi(m)$. Quando $Y = X$, as distâncias conjunta e marginais coincidem, de modo que ambas as faixas contêm apenas os $m - 1$ pontos estritamente interiores à caixa e toda parcela atinge o limite. $\blacksquare$

<!--en:89f60418-->
Para $n = 2{,}000$ e $m = 5$, esse teto vale $\psi(2000) - \psi(5) = 6.09$ nats, próximo de $\log(n/m) = 5.99$. Mesmo para $Y = X$ com $X$ contínuo, caso em que a informação mútua verdadeira é infinita, o KSG reporta $6.1$ nats, e dobrar o tamanho da amostra eleva esse teto em apenas cerca de $\log 2$. Estamos vendo novamente o teto $\log b$ do histograma, com vizinhanças adaptativas no lugar de intervalos: um estimador baseado em contagem de vizinhos pode reportar no máximo o logaritmo do número de vizinhanças distintas que a amostra comporta, aproximadamente $n/m$.

<!--en:d60936b0-->
### O KSG em Alta Dimensão

<!--en:93054143-->
Infelizmente, em dimensões mais altas o KSG falha bem abaixo de seu teto de tamanho amostral, e por uma razão geométrica. Considere $d$ cópias independentes do nosso par gaussiano, cada uma com $\rho = 0.9$, de modo que $X$ e $Y$ sejam vetores $d$-dimensionais. Como o logaritmo da razão de densidades decompõe-se em uma soma de $d$ termos independentes, a informação mútua é aditiva sobre coordenadas independentes, tornando o valor verdadeiro igual a $d \times 0.83$ nats.

<!--en:cbeebe65-->
O KSG apoia-se na hipótese de que as densidades conjunta e marginais sejam quase constantes em cada caixa de vizinhos, suposição que desmorona à medida que a dimensão cresce. Com $n = 2{,}000$ e $m = 5$, cada caixa captura uma fração $m/n = 0.0025$ da amostra. Se os pontos estivessem espalhados uniformemente em $2d$ dimensões, tal caixa cobriria uma fração $(m/n)^{1/(2d)}$ da amplitude dos dados ao longo de cada eixo: $0.05$ em $d = 1$, saltando para $0.47$ em $d = 4$ e $0.83$ em $d = 16$. No entanto, a dependência vive dentro de uma faixa estreita em torno de $y = \rho x$: dado $x$, cada coordenada de $y$ tem desvio padrão $\sqrt{1 - \rho^2} = 0.44$, cerca de $0.07$ da amplitude total (aproximadamente de $-3.3$ a $3.3$) da amostra. Uma caixa muitas vezes mais larga do que essa faixa borra a dependência exatamente como um intervalo de histograma excessivamente grosseiro. Executemos o KSG em $2{,}000$ amostras para $d = 1, 2, 4, 8, 16$, registrando tanto a estimativa quanto a contagem média nas faixas, junto com o caso $Y = X$ que atinge o teto.

<!--en:ab61d4da-->
Em uma e duas dimensões, o KSG permanece a cerca de $0.1$ nat da verdade. Já em $d = 4$, ele cai para cerca de $2.5$ nats diante de um valor verdadeiro de $3.3$, quase um nat inteiro abaixo. Depois disso, estagna: tanto em $d = 8$ quanto em $d = 16$, o KSG reporta pouco menos de $3$ nats mesmo enquanto a informação mútua verdadeira dobra de $6.6$ para $13.3$. Note que não é o teto de tamanho amostral que o detém aqui, já que $3$ nats é menos da metade do teto de $6.1$ nats impresso para $Y = X$.

<!--en:f70f0c6d-->
As contagens médias nas faixas revelam por que a estimativa estagna. Cada parcela vale aproximadamente $\log\frac{m\,n}{n_x n_y}$, portanto a estimativa só pode subir se as faixas marginais se esvaziarem. Elas caem de cerca de $70$ pontos em $d = 1$ para cerca de $31$ em $d = 4$, estabilizando-se perto de $26$. Para manter as caixas tão locais em $d = 16$ quanto eram em $d = 1$, precisaríamos de $m/n = 0.05^{32}$, o que exigiria uma amostra de aproximadamente $10^{42}$ pontos. O tamanho de amostra necessário para preservar vizinhanças locais cresce exponencialmente com a dimensão.

<!--en:6409dd96-->
### Limites da Estimação Livre de Distribuição

<!--en:847d5a74-->
Talvez um estimador mais engenhoso pudesse contornar esse gargalo. Para testar essa esperança, peçamos algo mais fraco do que uma medição exata: um *limite inferior*. Especificamente, buscamos uma função $B$ de $n$ amostras tal que $B \leq I(X; Y)$ com probabilidade de pelo menos $0.95$ *para toda distribuição* do par $(X, Y)$. (Qualquer nível de confiança acima de $1/2$ funcionaria igualmente bem.) Limites inferiores também são o que interessa ao aprendizado de representações, pois queremos ter confiança de que duas visões compartilham uma grande quantidade de informação.

<!--en:abefb29f-->
O caso mais simples possível já revela a barreira fundamental. Tome $Y = X$ para uma variável discreta $X$, de modo que $I(X; Y) = H(X)$. Se um estimador trata os símbolos discretos como rótulos arbitrários sem métrica ou ordenação embutida, ele não pode explorar *quais* símbolos apareceram. Tudo o que pode inspecionar é o padrão de repetições: quantos valores distintos apareceram uma vez, quantos apareceram duas vezes, e assim por diante. Esse resumo é chamado de *tipo* da amostra, e supomos que $B$ dependa apenas dele. Quatro passos curtos estabelecem o limite, com o terceiro passo realizando o trabalho decisivo:

<!--en:c712b58c-->
1. Seja $X$ uniforme sobre $M$ símbolos e sorteie $n$ amostras. Qualquer par fixo de sorteios colide com probabilidade $1/M$; logo, pelo limite da união, a probabilidade de que *algum* par entre os $n(n-1)/2$ pares coincida é de no máximo $n(n-1)/(2M)$.

<!--en:874ebf9a-->
1. Aplique a garantia de $0.95$ à distribuição uniforme sobre $M = n^2$ símbolos, cuja entropia é $2 \log n$: em uma amostra sorteada *dessa* distribuição, $B \leq 2 \log n$ com probabilidade de pelo menos $0.95$.

<!--en:f6b84371-->
1. Pelo primeiro passo, uma amostra de tamanho $n$ extraída de $M = n^2$ símbolos consiste em $n$ valores distintos com probabilidade maior do que $\tfrac{1}{2}$. Como dois eventos cujas probabilidades somam mais do que $1$ precisam se intersectar, existe pelo menos uma amostra com todos os valores distintos na qual $B \leq 2 \log n$.

<!--en:8dce8dad-->
1. Toda amostra com $n$ valores distintos tem exatamente o mesmo tipo, de modo que $B$ deve retornar o mesmo valor (no máximo $2 \log n$) em *toda* amostra de valores distintos, não importa qual distribuição a tenha gerado de fato.

<!--en:a4b70352-->
Agora teste esse limite em uma distribuição uniforme sobre $M = 2^{256}$ símbolos, cuja entropia é $256 \ln 2 = 177$ nats. Com $n = 10^6$ amostras, todos os sorteios são distintos com probabilidade de pelo menos $1 - 4.3 \times 10^{-66}$, e nessa amostra $B$ pode certificar no máximo $2 \log 10^6 = 27.6$ nats. Um milhão de amostras não pode garantir $177$ nats; na verdade, não pode garantir nem sequer $30$. O Exercício :exref:`ex_mdl-mutual-information-entropy-bounds-samples` refina a constante e pergunta quantas amostras seriam necessárias.

<!--en:a2269804-->
:citet:`McAllester.Stratos.2020` demonstraram o teorema geral sem restringir o estimador a depender apenas do tipo da amostra:

<!--en:ef794072-->
> **Teorema (McAllester–Stratos, informal).** Qualquer limite inferior livre de distribuição para $I(X; Y)$ válido com confiança fixa a partir de $n$ amostras é $O(\log n)$.

<!--en:cf8b4c36-->
A invariância da informação mútua está por trás dessa barreira. Como qualquer rerrotulação invertível de $X$ ou $Y$ mantém $I(X; Y)$ inalterada (:numref:`sec_mdl-mi-nonlinear-correlation`), um estimador que não faça suposições sobre as coordenadas deve comportar-se de modo consistente sob toda rerrotulação possível, restando-lhe apenas o padrão de repetições com que trabalhar. Para ultrapassar $O(\log n)$, um estimador precisa supor algo sobre os dados. O KSG supõe que as distâncias entre coordenadas têm significado e que as densidades são suaves, produzindo uma estimativa sem garantia em amostras finitas. Os limites variacionais da :numref:`sec_mdl-mi-variational-bounds` podem reportar números maiores do que $\log n$, e na :numref:`subsec_mdl-exact-critics` veremos até que ponto podemos de fato confiar neles quando fazem isso.

<!--en:94492634-->
### O Debate sobre a Fase de Compressão

<!--en:b5fd2fab-->
As duas limitações que acabamos de ver, histogramas dependentes de coordenadas e o teto logarítmico da amostra, lançam luz sobre um famoso debate no aprendizado profundo. :citet:`Shwartz-Ziv.Tishby.2017` treinaram um pequeno classificador nos $4{,}096$ padrões binários de $12$ bits, discretizaram em intervalos as ativações de cada camada oculta $Z$ ao longo do treinamento e traçaram estimativas de $I(X; Z)$ e $I(Y; Z)$ para a entrada $X$ e o rótulo $Y$. Eles observaram uma breve fase de *ajuste* na qual ambas as grandezas subiam, seguida de uma longa fase de *compressão* na qual $I(X; Z)$ caía enquanto $I(Y; Z)$ permanecia alta, e propuseram que essa compressão explica por que redes profundas generalizam. Mais tarde, :citet:`Saxe.Bansal.Dapello.ea.2018` mostraram que essa fase de compressão aparece com ativações saturantes como $\tanh$, mas desaparece com ativações ReLU, embora redes ReLU generalizem tão bem quanto as outras.

<!--en:4c37c980-->
O que o histograma estava realmente medindo? Em uma rede determinística, a ativação discretizada $Z_{\textrm{bin}}$ é uma função determinística da entrada $X$. Consequentemente, $H(Z_{\textrm{bin}} \mid X) = 0$, e a estimativa discretizada simplifica-se para $I(X; Z_{\textrm{bin}}) = H(Z_{\textrm{bin}})$, simplesmente a entropia das ativações discretizadas. Essa grandeza nunca pode exceder o logaritmo do número de entradas, $\ln 4096 = 8.3$ nats, e cai sempre que entradas distintas colapsam na mesma célula do histograma, exatamente o que ocorre quando o treinamento leva unidades saturantes $\tanh$ para os dois intervalos externos próximos de $\pm 1$. A verdadeira informação mútua $I(X; Z)$ jamais se altera: enquanto entradas distintas produzirem ativações distintas, $I(X; Z) = H(X)$ para um conjunto finito de entradas, e para entradas contínuas $I(X; Z)$ é infinita (:numref:`subsec_mdl-mi-gaussian`). As curvas traçadas acompanham como as ativações se agrupam em intervalos fixos, uma propriedade do estimador e não da informação mútua verdadeira da rede (Exercício :exref:`ex_mdl-mutual-information-compression-phase`).

<!--en:428685aa-->
## Limites Inferiores Variacionais

<!--en:a3930210-->
Como a contagem não consegue medir grande informação mútua em altas dimensões, os métodos variacionais mudam o objetivo. Em vez de estimar diretamente as densidades desconhecidas em $\log\frac{p(x, y)}{p(x)\,p(y)}$, introduzimos um modelo auxiliar construído de modo que sua pontuação esperada seja garantidamente um *limite inferior* para $I(X; Y)$, por mais imperfeito que seja o modelo. Treinar o modelo para maximizar essa esperança aperta o limite sem jamais ultrapassar $I(X; Y)$. A estimação transforma-se, assim, em otimização. Sua saída carrega duas fontes distintas de erro: o erro de aproximação do modelo auxiliar, que pode ficar aquém do modelo ótimo, e o erro amostral, pois precisamos substituir esperanças populacionais por médias em lotes finitos.

<!--en:7f574edb-->
Examinamos quatro limites variacionais em sequência, unificados em um mesmo arcabouço por :citet:`Poole.Oord.Alemi.ea.2019`. O primeiro usa um decodificador normalizado (Barber–Agakov). Os dois seguintes usam uma função de pontuação não normalizada, produzindo o limite de Donsker–Varadhan (DV) e o limite de Nguyen, Wainwright e Jordan (NWJ). O quarto, InfoNCE, é importante o bastante para merecer uma seção própria. Todas as demonstrações apoiam-se em uma única ferramenta, a desigualdade de Gibbs (:numref:`sec_mdl-information_theory`): uma divergência KL é sempre não negativa.

<!--en:add03a2d-->
### O Limite de Barber–Agakov

<!--en:1f196e36-->
O limite variacional mais simples substitui a distribuição a posteriori desconhecida $p(x \mid y)$ por um modelo tratável $q(x \mid y)$.

<!--en:b175d34a-->
**Proposição (limite de Barber–Agakov).** *Para qualquer densidade condicional $q(x \mid y)$,*

<!--en:5e9dca84-->
*com igualdade se e somente se $q(x \mid y) = p(x \mid y)$. Para $X$ contínuo, a entropia diferencial $h(X)$ substitui $H(X)$.*

<!--en:70e5b252-->
**Demonstração.** Partindo de $I(X; Y) = H(X) - H(X \mid Y)$, subtraímos o lado direito da :eqref:`eq_mdl-ba_bound`:

<!--en:4442bf1c-->
A desigualdade decorre da desigualdade de Gibbs aplicada a cada $y$ e tomada em média sobre $P_Y$. A igualdade vale se e somente se a divergência KL se anular para todo $y$, o que significa $q(x \mid y) = p(x \mid y)$. $\blacksquare$

<!--en:19a47021-->
O limite de Barber–Agakov :cite:`Barber.Agakov.2003` oferece uma leitura em teoria da informação de um codificador-decodificador: se um decodificador $q(x \mid y)$ reconstrói $X$ a partir de $Y$ com baixa entropia cruzada, então $X$ e $Y$ devem compartilhar uma grande quantidade de informação. Sua limitação prática é o termo $H(X)$, em geral desconhecido. Felizmente, $H(X)$ não depende de $q$, de modo que *maximizar* o limite em relação a $q$ jamais exige conhecê-lo. Escrever $H(X) = -\mathbb{E}[\log p(x)]$ produz a forma equivalente em razão $I(X; Y) \geq \mathbb{E}\left[\log \left(q(x \mid y)/p(x)\right)\right]$, que será o passo decisivo na demonstração do limite InfoNCE.

<!--en:97f2d977-->
Ao longo desta seção, dizemos que um modelo *certifica* o valor de seu limite. Tenha em mente que essa certificação vale no nível de esperanças populacionais; a média em um lote finito apenas estima o valor certificado e pode flutuar para cima ou para baixo dele.

<!--en:e4dd48ee-->
Um classificador padrão é um caso particular conhecido. Pela simetria da informação mútua, podemos trocar $X$ e $Y$ e tratar um classificador $q(y \mid x)$ como um decodificador do rótulo. Isso recupera o certificado de perda da :numref:`subsec_mdl-loss-certificate`: para $k$ classes balanceadas e entropia cruzada retida $L$, $I(X; Y) \geq \log k - L$. Como $L \geq 0$, um classificador de $10$ classes nunca pode certificar mais do que $\ln 10 = 2.30$ nats. O InfoNCE assumirá exatamente essa mesma forma.

<!--en:d131eb52-->
Nosso par gaussiano ilustra quanto um decodificador mal especificado pode perder. Treinar um preditor apenas pelo erro quadrático corresponde a um decodificador gaussiano de variância unitária $q(x \mid y) = \mathcal{N}(x; a y, 1)$. Como $h(X) = \tfrac{1}{2}\log(2\pi e)$, o limite de Barber–Agakov resulta em $\tfrac{1}{2} - \tfrac{1}{2}\mathbb{E}[(X - aY)^2] = \tfrac{1}{2} - \tfrac{1}{2}(1 - 2a\rho + a^2)$, que atinge seu máximo em $a = \rho$ com valor $\rho^2/2$. Em $\rho = 0.9$, esse decodificador certifica apenas $0.41$ nats dos $0.83$ verdadeiros e, por mais próximo que $\rho$ chegue de $1$, ele jamais pode certificar mais do que $\tfrac{1}{2}$ nat. A informação ausente é a penalidade por fixar a variância do decodificador em $1$ em vez de ajustá-la à variância condicional verdadeira $1 - \rho^2$ (Exercício :exref:`ex_mdl-mutual-information-ba-gaussian-decoder`).

<!--en:fb24f022-->
### O Limite de Donsker–Varadhan

<!--en:7abcc768-->
Nosso segundo limite remove ambas as exigências de Barber–Agakov: não requer nem $H(X)$ nem uma densidade normalizada $q$. Como a informação mútua é a divergência KL da distribuição conjunta para o produto de suas marginais (:numref:`sec_mdl-mutual-information`), qualquer limite inferior para a divergência KL delimita de imediato $I(X; Y)$. O limite de Donsker–Varadhan alcança isso usando uma função de pontuação arbitrária $T$, chamada de *crítico* (como na :numref:`sec_mdl-f-gan-dual`), sem nenhuma restrição de normalização.

<!--en:84d548f5-->
**Proposição (limite de Donsker–Varadhan).** *Para distribuições $P$ e $Q$ e qualquer função $T$ para a qual $\mathbb{E}_P[T]$ esteja definida e $\mathbb{E}_Q[e^T] < \infty$,*

<!--en:b82e0765-->
*com igualdade se e somente se $T = \log \frac{dP}{dQ} + c$ para alguma constante $c$. Quando $P \ll Q$ e a divergência é finita, o supremo sobre $T$ atinge $D_{\textrm{KL}}(P \| Q)$, fornecendo a representação de Donsker–Varadhan da divergência KL* :cite:`Donsker.Varadhan.1983`.

<!--en:d0bcebbb-->
**Demonstração.** Se $P$ não for absolutamente contínua em relação a $Q$, o lado esquerdo será infinito e a desigualdade será trivial. Caso contrário, use o crítico para reponderar $Q$: defina a *distribuição inclinada* $\tilde{Q}$ com densidade $\tilde{q}(x) = q(x)\, e^{T(x)} / Z$, em que $Z = \mathbb{E}_Q[e^T]$ é a constante normalizadora. Então

<!--en:47a0418a-->
pela desigualdade de Gibbs. A igualdade vale se e somente se $P = \tilde{Q}$, o que significa $p/q = e^{T}/Z$ ou, de forma equivalente, $T = \log(p/q) + \log Z$. $\blacksquare$

<!--en:3b8f10b6-->
A folga no limite é simplesmente $D_{\textrm{KL}}(P \| \tilde{Q})$, de modo que um crítico é preciso exatamente quando inclinar $Q$ por $e^T$ reproduz $P$. Observe também que deslocar $T$ por qualquer constante $c$ cancela-se entre os dois termos. Tomar $P = P_{X,Y}$ e $Q = P_X \otimes P_Y$ fornece um limite inferior para a informação mútua para qualquer crítico $T(x, y)$:

<!--en:b36b5b54-->
cujo crítico ótimo é $\textrm{pmi}(x, y)$ a menos de uma constante aditiva arbitrária. Na prática, estimamos a primeira esperança tomando a média de $T$ sobre os pares observados e a segunda tomando a média de $e^T$ sobre pares desemparelhados do mesmo minilote. Parametrizar $T$ com uma rede neural produz o *MINE* (mutual information neural estimation) :cite:`Belghazi.Baratin.Rajeshwar.ea.2018`.

<!--en:76a55418-->
### O Limite NWJ

<!--en:3434f65c-->
Embora o limite de Donsker–Varadhan seja exato em esperança, o logaritmo fora de $\mathbb{E}_Q[e^T]$ cria um viés sutil em minilotes. Como $\log$ é côncavo, a desigualdade de Jensen implica que o logaritmo de uma média em lote é, em média, menor do que o logaritmo da esperança verdadeira. Subtrair um número menor empurra a estimativa em lote $\overline{T} - \log \overline{e^T}$ *para cima* em média, uma propriedade indesejável para o estimador de um limite inferior.

<!--en:0bf96af9-->
Podemos eliminar o logaritmo usando a desigualdade elementar da tangente $\log z \leq z/e$, válida para todo $z > 0$ com igualdade em $z = e$. Aplicá-la a $Z = \mathbb{E}_Q[e^T]$ na :eqref:`eq_mdl-dv_bound` fornece, para todo crítico $T$,

<!--en:29a65e98-->
Este é o *limite NWJ* :cite:`Nguyen.Wainwright.Jordan.2010`. Para qualquer crítico fixo $T$, o NWJ nunca é maior do que o DV, coincidindo com ele apenas quando $Z = e$. Ele é exato em $T^* = 1 + \textrm{pmi}$: enquanto o DV é invariante à soma de uma constante ao crítico, o NWJ fixa essa constante em $1$. Escrever $e^{-1}\, \mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ mostra que o NWJ é simplesmente o limite dual geral de f-divergência da :numref:`sec_mdl-f-gan-dual` especializado para a divergência KL, $D_{\textrm{KL}}(P \| Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T-1}]$, lá deduzido a partir da conjugada convexa de $u \log u$. Para a divergência KL, Donsker–Varadhan refina estritamente esse limite geral.

<!--en:4199ee47-->
Como nenhum logaritmo envolve a segunda esperança, avaliar a :eqref:`eq_mdl-nwj_bound` em um minilote produz uma estimativa *não viesada* do limite inferior. Não viesada, porém, não significa confiável. No crítico ótimo, $e^{T^*-1} = e^{\textrm{pmi}}$ é a razão de densidades $p(x,y)/(p(x)p(y))$. Sua esperança sobre pares independentes vale $1$, mas quando $X$ e $Y$ são fortemente dependentes, essa esperança é dominada por uma fração minúscula de valores imensos misturados a muitos valores próximos de zero. Qualquer lote que deixe de capturar esses picos raros subestima severamente o segundo termo e, por consequência, ultrapassa o limite. Quantificaremos e mediremos esse comportamento na :numref:`subsec_mdl-exact-critics`.

<!--en:e42a6222-->
## InfoNCE

<!--en:3cf9d5d7-->
### A Perda Contrastiva

<!--en:99929156-->
Como o termo exponencial $e^T$ nos limites DV e NWJ não é normalizado, um único par extremo pode dominar um lote inteiro. O InfoNCE evita essa instabilidade ao normalizar *dentro* do lote, forçando os candidatos a competir entre si. Especificamente, sorteamos um par *positivo* $(x, y^+) \sim P_{X,Y}$, chamando $x$ de *âncora*, acompanhado de $N - 1$ *negativos* $y_2, \ldots, y_N$ sorteados independentemente da marginal $P_Y$. Pontuamos todos os $N$ candidatos com um crítico $T(x, y)$ e passamos as pontuações por um softmax para prever qual candidato é o par verdadeiro. A *perda InfoNCE* :cite:`Oord.Li.Vinyals.2018` é a entropia cruzada resultante:

<!--en:fedf1620-->
em que a esperança percorre tanto o par positivo quanto os $N - 1$ negativos. A estimativa correspondente da informação mútua subtrai essa perda de $\log N$:

<!--en:7be06814-->
Alguns artigos escrevem o denominador como uma média $\frac{1}{N}\sum_{j=1}^N e^{T(x, y_j)}$, caso em que a razão logarítmica esperada iguala diretamente $\hat{I}_{\textrm{NCE}}$. Conceitualmente, $\mathcal{L}_{\textrm{NCE}}$ é simplesmente uma entropia cruzada de $N$ classes cujas classes são os demais exemplos do lote em vez de rótulos fixos. Esse é o objetivo de treinamento por trás de CPC, SimCLR e CLIP :cite:`Oord.Li.Vinyals.2018,Chen.Kornblith.Norouzi.ea.2020,radford2021learning`, nos quais $x$ e $y$ são duas visões ou duas modalidades de um mesmo exemplo e os exemplos restantes do lote servem como negativos.

<!--en:983c9e5c-->
![A tarefa do InfoNCE. Esquerda: uma âncora $x$ é pontuada pelo crítico contra seu par positivo $y^+$, sorteado conjuntamente com ela, e $N-1$ negativos sorteados independentemente da marginal; os raios trazem as pontuações $T(x, y_j)$. Direita: um softmax sobre as $N$ pontuações deve identificar o positivo. A entropia cruzada resultante certifica $I(X;Y) \geq \log N - \mathcal{L}_{\textrm{NCE}}$, um limite que jamais pode exceder $\log N$.](../img/mdl-it-infonce-pos-neg.svg)

<!--en:24110e1d-->
A :numref:`fig_mdl-infonce-pos-neg` ilustra essa configuração. No menor caso não trivial, $N = 2$, o modelo enfrenta um único negativo e a perda reduz-se à entropia cruzada binária: distinguir o par verdadeiro de um distrator. Mesmo um modelo perfeito só consegue então demonstrar que escolheu a opção certa entre duas, de modo que a estimativa fica limitada a $\ln 2 = 0.69$ nats.

<!--en:897a201e-->
### O Limite InfoNCE

<!--en:42b91ade-->
A proposição a seguir confirma que minimizar a perda InfoNCE certifica um limite inferior para a informação mútua e mostra de onde vem o teto $\log N$ :cite:`Poole.Oord.Alemi.ea.2019`.

<!--en:14fcad0d-->
**Proposição (limite InfoNCE).** *Para qualquer crítico mensurável $T$ e qualquer $N \geq 1$,*

<!--en:9a253bce-->
*Além disso, o lado direito vale no máximo $\log N$.*

<!--en:39f46a17-->
**Demonstração.** Rotule os candidatos como $y_1 = y^+, y_2, \ldots, y_N$ e reúna-os em uma única sacola aleatória $V = (Y_1, \ldots, Y_N)$, em que os negativos $Y_{2:N}$ são independentes de $(X, Y_1)$. A estratégia consiste em substituir $Y$ pela sacola $V$, construir uma distribuição condicional normalizada sobre sacolas dado $X$ e aplicar o limite de Barber–Agakov.

<!--en:c8aa1ae5-->
*Passo 1: negativos independentes não acrescentam informação.* Pela regra da cadeia da informação mútua (:numref:`sec_mdl-mutual-information`), $I(X; Y_1, Y_{2:N}) = I(X; Y_1) + I(X; Y_{2:N} \mid Y_1)$. Como $Y_{2:N}$ é independente de $(X, Y_1)$, permanece independente de $X$ dado $Y_1$. O segundo termo vale portanto $0$, resultando em $I(X; V) = I(X; Y)$.

<!--en:74a797fb-->
*Passo 2: a razão softmax define um modelo normalizado.* Aqui está o cálculo decisivo. Defina a pontuação softmax reescalonada

<!--en:13f02a28-->
que assume valores em $(0, N]$. Seja $p(v)$ a distribuição de uma sacola de $N$ sorteios independentes de $P_Y$, incluindo a primeira posição. Como todos os $N$ elementos são i.i.d., permutá-los deixa $p(v)$ inalterada. Consequentemente, todas as $N$ razões $e^{T(x, Y_i)} / \left(\frac{1}{N}\sum_j e^{T(x, Y_j)}\right)$ têm a mesma esperança sob $p(v)$, e para todo $x$ fixo temos

<!--en:39e308f0-->
Logo, $q(v \mid x) = p(v)\, \gamma(x, v)$ é uma distribuição de probabilidade condicional válida sobre sacolas.

<!--en:0463ecd4-->
*Passo 3: aplique Barber–Agakov à sacola.* Como $Y_1$ tem marginal $P_Y$ e é independente de $Y_{2:N}$, a distribuição marginal de $V$ também é $p(v)$. Aplicando a forma em razão da :eqref:`eq_mdl-ba_bound` a $(X, V)$ com os papéis das duas variáveis trocados (usando a simetria de $I$), obtemos

<!--en:e469f5b6-->
A igualdade final vale porque $\log \gamma$ é igual a $\log N$ mais a log-probabilidade softmax atribuída ao positivo. Combinar isso com o Passo 1 demonstra o limite. Por fim, como a probabilidade softmax do positivo não pode exceder $1$, temos $\mathcal{L}_{\textrm{NCE}} \geq 0$ e, portanto, o lado direito vale no máximo $\log N$. $\blacksquare$

<!--en:51344a5a-->
Intuitivamente, escolher o par verdadeiro entre $N$ candidatos, mesmo com erro zero, demonstra no máximo $\log N$ nats: a informação contida em uma única escolha entre $N$ alternativas. Nenhum crítico consegue extrair mais informação dessa tarefa, assim como um classificador de $10$ classes jamais poderia certificar mais do que $\ln 10$ nats. Aumentar $N$ eleva o teto, o que é uma das motivações apontadas para os grandes lotes de métodos contrastivos como CPC, SimCLR e CLIP. Essa não é toda a história: como veremos no final da seção, um limite mais apertado não é o que torna uma representação boa. A perda é minimizada por qualquer crítico da forma $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$, em que $c(x)$ é uma função arbitrária apenas da âncora (Exercício :exref:`ex_mdl-mutual-information-optimal-critic`).

<!--en:094579b7-->
### O Teto com um Crítico Exato

<!--en:8185c195-->
Seria natural esperar que, com o crítico exato $T = \textrm{pmi}$, $\hat{I}_{\textrm{NCE}}$ acompanhasse a verdadeira $I(X; Y)$ até $\log N$ e depois se estabilizasse em uma quina abrupta. Substituir $T = \textrm{pmi}$ na :eqref:`eq_mdl-infonce_est` revela um comportamento mais suave, e mais sóbrio:

<!--en:c0c6758f-->
A estimativa é igual à informação mútua verdadeira menos um termo de folga, que é não negativo pela proposição. Podemos estimar o tamanho dessa folga com uma conta rápida de aproximação. Dentro do logaritmo encontra-se uma média de $N$ termos: os $N - 1$ negativos são independentes de $x$, logo cada um tem média $1$ (a segunda identidade que verificamos no início da seção), contribuindo com aproximadamente $1$ para a média; enquanto isso, o positivo contribui com $e^{\textrm{pmi}(x, y^+)}/N$, que vale cerca de $e^I / N$ para um par típico. Substituir a média aleatória por esse valor típico fornece

<!--en:f30197db-->
O lado direito é um mínimo suave entre $I$ e $\log N$. Ele acompanha $I$ de perto quando $e^I \ll N$, aproxima-se de $\log N$ quando $e^I \gg N$ e curva-se bem abaixo de ambos na região de transição: exatamente em $I = \log N$, ele marca $\log N - \log 2$, ficando $0.69$ nats abaixo. Nosso palpite inicial esqueceu que o positivo aparece dentro de seu próprio denominador ao lado de negativos cuja média é $1$; o positivo só domina o denominador quando $e^I$ supera em muito $N$.

<!--en:f3caa92d-->
Como substituir uma média de cauda pesada por sua esperança é uma heurística aproximada, convém verificar empiricamente a :eqref:`eq_mdl-infonce-smooth-min`. Para $N = 128$ e $I = 4$, ela prevê $3.6$ nats mesmo quando o teto $\ln 128 = 4.85$ ainda parece confortavelmente distante. Abaixo, pontuamos todos os $N \times N$ pares de um lote simultaneamente: a linha $i$ pareia a âncora $x_i$ com cada $y_j$, de modo que seu elemento diagonal é o positivo e os $N - 1$ elementos fora da diagonal são seus negativos. Embora as linhas compartilhem candidatos, o limite permanece válido (Exercício :exref:`ex_mdl-mi-estimation-in-batch-negatives`). Variemos $I(X; Y)$ para $N = 16$, $128$ e $1024$ (tetos de $2.77$, $4.85$ e $6.93$ nats) e comparemos as estimativas empíricas com a verdade.

<!--en:9c31c223-->
Nenhuma das curvas apresenta uma quina abrupta. Cada uma afasta-se cedo da diagonal e curva-se suavemente rumo ao seu teto, com todos os nove valores impressos ficando a menos de $0.1$ nat da :eqref:`eq_mdl-infonce-smooth-min`. Em $I = 1$, todos os tamanhos de lote ficam a cerca de $0.1$ nat da verdade. Em $I = 4$, um lote de $128$ reporta apenas $3.7$ nats, e até $N = 1024$ começa a ficar ligeiramente para trás. Em $I = 7$, logo acima de seu teto de $6.93$, $N = 1024$ reporta apenas $6.3$.

<!--en:98750ce8-->
Dois fatos exatos explicam por que isso acontece. Primeiro, a média dentro do logaritmo é pelo menos o próprio termo do positivo $e^{\textrm{pmi}(x, y^+)}/N$, de modo que a folga vale pelo menos $\mathbb{E}[\textrm{pmi}(x, y^+)] - \log N = I - \log N$, recuperando o teto $\log N$. Segundo, a folga desaparece apenas no limite $N \to \infty$ (Exercício :exref:`ex_mdl-mutual-information-optimal-critic`). O teto rígido $\log N$ é apenas o sintoma mais visível dessa folga de lote finito.

<!--en:0457c836-->
Essa compressão suave também torna a estimativa difícil de inverter. Com $N = 128$, uma leitura de $3.7$ corresponde a $4$ nats e uma leitura próxima de $4.75$ corresponde a $7$ nats, espremendo todos os valores verdadeiros de $4$ nats até o infinito nos $1.2$ nats superiores da escala.

<!--en:057c7acd-->
A classificação de imagens coloca esses números em perspectiva. Suponha que duas visões de uma imagem determinem cada uma sua classe entre $1{,}000$ categorias balanceadas. Como o rótulo é uma função de qualquer uma das visões, a desigualdade de processamento de dados (:numref:`subsec_mdl-dpi`) implica que as duas visões compartilham pelo menos a entropia do rótulo, $\ln 1000 = 6.91$ nats. Uma perda InfoNCE com $N = 128$ candidatos jamais pode certificar algo próximo disso, e mesmo com $N = 1024$ a estimativa marca apenas $6.3$ quando a informação compartilhada verdadeira é $7$. Saber se duas visões retêm informação suficiente para classificação refinada simplesmente não pode ser lido diretamente de um número assim.

<!--en:e2d82e61-->
### Comparação com Críticos Exatos

<!--en:537cb5ba-->
Podemos agora comparar DV, NWJ e InfoNCE em igualdade de condições: tamanho de lote $N = 128$, cada um recebendo o crítico ótimo exato $T^* = 1 + \textrm{pmi}$ (somar uma constante deixa o InfoNCE inalterado). O DV e o NWJ extraem seus pares independentes dos $N$ pares desemparelhados do lote, e o comportamento de cauda pesada que observamos anteriormente permite prever o que acontecerá antes mesmo de executar uma única linha de código.

<!--en:dfa2561c-->
Um par conjunto típico tem pmi próxima de $I$. Sob a distribuição produto $P_X \otimes P_Y$, um par assim ocorre com probabilidade aproximada $e^{-I}$, já que $p(x)\,p(y) = p(x, y)\,e^{-\textrm{pmi}}$. Em outras palavras, cerca de um par desemparelhado em $e^I$ parece plausível o bastante para passar por um par genuíno. Cada um desses *pares raros* carrega um peso enorme $e^{\textrm{pmi}} \approx e^I$, e juntos eles respondem por toda a esperança $\mathbb{E}[e^{\textrm{pmi}}] = 1$. Um lote de tamanho $N$ contém em média cerca de $N e^{-I}$ pares desse tipo: cerca de seis em $I = 3$, dois em $I = 4$ e apenas $0.3$ em $I = 6$.

<!--en:19a0e6c5-->
Enquanto um lote contiver vários pares raros, sua média amostral de $e^{\textrm{pmi}}$ permanecerá próxima de $1$ e os três limites deverão concordar. Assim que a contagem esperada $N e^{-I}$ cai abaixo de $1$, a maioria dos lotes não contém nenhum par raro. Chame tal lote de *carente* (starved). Em um lote carente, a média de $e^{\textrm{pmi}}$ fica próxima de zero: o NWJ reporta então a média no lote de $T^*$ menos quase nada (cerca de $I + 1$, um nat acima do real), enquanto o DV subtrai o logaritmo de um número minúsculo e superestima o valor por muitos nats.

<!--en:94d14f76-->
Como o NWJ é não viesado, algo precisa compensar esses lotes carentes. Esse contrapeso é um lote *premiado* (hit), aquele que por acaso contém um par desemparelhado com $e^{\textrm{pmi}} \geq N$. Um único par desse tipo soma pelo menos $1$ à média de $e^{\textrm{pmi}}$ no lote e puxa o NWJ para baixo em pelo menos um nat, deixando-o perto de $I$ ou ocasionalmente muito abaixo. Em $I = 6$, um par raro tem $e^{\textrm{pmi}} \approx e^6 = 403 > N$, de modo que todo lote que contenha um deles é um lote premiado. Com uma média de $0.3$ par raro por lote, cerca de um lote em quatro deve ser premiado, enquanto a maioria dos lotes restantes fica carente.

<!--en:2b5330df-->
O InfoNCE comporta-se de maneira completamente diferente. Como normaliza dentro do lote, um negativo convincente afeta no máximo uma linha do softmax. Ele deve manter-se estável exatamente onde a :eqref:`eq_mdl-infonce-smooth-min` prevê, em torno de $4.6$ nats em $I = 6$. Observe que a transição $N e^{-I} \approx 1$ ocorre em $I \approx \ln N$. O logaritmo do tamanho do lote limita o DV e o NWJ tanto quanto limita o InfoNCE; o DV e o NWJ apenas escondem esse limite atrás de uma variância explosiva em vez de um teto visível.

<!--en:774b2ff0-->
Testemos essas previsões sorteando $200$ lotes em cada nível de $I$. Como distribuições de cauda pesada distorcem médias e desvios padrão amostrais, reportamos a mediana e a amplitude interquartil de cada limite, junto com a média amostral do NWJ. As duas últimas colunas acompanham a fração de lotes carentes (média de $e^{\textrm{pmi}} < 0.1$) e a fração de lotes premiados ($\max e^{\textrm{pmi}} \geq N$), e o gráfico compara as três medianas.

<!--en:02bcc338-->
Até $I = 3$, todas as três medianas permanecem a cerca de $0.2$ nat da verdade, quase nenhum lote é carente ou premiado, e o InfoNCE exibe a menor dispersão. Acima desse ponto, os lotes carentes surgem exatamente como previsto: no máximo cerca de um em dez em $I = 4$, aproximadamente um terço em $I = 5$ e mais da metade em $I = 6$.

<!--en:a3da71dd-->
Na linha $I = 6$, a mediana do NWJ sobe para cerca de $7 = I + 1$, com seu quartil superior logo acima dela, o que significa que metade dos lotes superestima o valor em aproximadamente um nat inteiro. O quarto aproximado de lotes premiados puxa a média amostral de volta para cerca de meio nat de $6$. O DV sai-se ainda pior: sua mediana fica vários nats acima da verdade, e seu quartil superior atinge a casa das dezenas, lançando sua curva para fora do topo do gráfico. O InfoNCE, em contrapartida, marca firmes $4.6$ nats com amplitude interquartil inferior a $0.1$.

<!--en:bac98070-->
Também podemos calcular analiticamente a dispersão do NWJ. Seu termo de pares desemparelhados é uma média em lote de $e^{\textrm{pmi}}$, cuja variância é $(e^{2I} - 1)/N$. Em $I = 6$ e $N = 128$, isso resulta em um desvio padrão de $36$ nats, impulsionado por lotes premiados extremos tão raros que $200$ sorteios raramente contêm um deles (Exercício :exref:`ex_mdl-mi-estimation-heavy-tails`).

<!--en:a1f9bc96-->
Nada disso contradiz as desigualdades variacionais, que valem para esperanças populacionais. Mostra, antes, como os limites variacionais conciliam-se com o limite livre de distribuição da :numref:`subsec_mdl-mi-distribution-free`. O InfoNCE não pode exceder $\log N$ (com $N$ no máximo igual ao tamanho da amostra), obedecendo portanto ao limite logarítmico por construção. O DV e o NWJ são livres para reportar números maiores, mas sempre que fazem isso suas estimativas em lote deixam de ser limites inferiores confiáveis.

<!--en:4105d2a8-->
### Treinando um Crítico

<!--en:30099ef7-->
Em aplicações reais não conhecemos a pmi verdadeira, de modo que o crítico precisa ser aprendido a partir dos dados. Quando uma perda contrastiva reporta menos do que a informação mútua verdadeira, como saber se a diferença vem de um crítico imperfeito ou da folga do próprio limite? Para responder a isso, treinemos um crítico de codificador duplo exatamente na forma usada por CLIP e SimCLR: duas pequenas redes $g, h : \mathbb{R} \to \mathbb{R}^{16}$ codificam $x$ e $y$ em embeddings, e o crítico é seu produto interno $T(x, y) = g(x)^\top h(y)$. Calcular todas as $N \times N$ pontuações de um lote exige então apenas uma multiplicação matricial das duas matrizes de embeddings, reduzindo $N^2$ avaliações de rede para $2N$. Geramos dois conjuntos disjuntos de $4{,}096$ pares em $\rho = 0.99$ (informação verdadeira de $1.96$ nats), um para treinamento e outro para avaliação.

<!--en:b4a0664f-->
Cada codificador é um perceptron multicamadas com duas camadas ocultas de $64$ unidades ReLU e inicialização uniforme de Glorot. Na matriz resultante de pontuações $N \times N$, a perda InfoNCE é simplesmente a entropia cruzada multiclasse padrão na qual a classe-alvo da linha $i$ é $i$, o índice de seu par positivo na diagonal.

<!--en:816d31e6-->
Treinamos por $1{,}000$ passos do Adam com taxa de aprendizado $10^{-3}$ em minilotes de $N = 128$ pares amostrados do conjunto de treinamento e, em seguida, encapsulamos o modelo treinado como `critic_np` para que aceite arrays NumPy exatamente como `exact_scores`.

<!--en:ed28a5ed-->
Para separar de forma limpa o erro do crítico da folga do limite, avaliamos tanto o crítico aprendido quanto o crítico exato nos *mesmos* lotes retidos. Abaixo, particionamos o conjunto de avaliação em lotes disjuntos de tamanho $N \in \{2, 8, 32, 128\}$ e calculamos a média do limite InfoNCE sobre eles. Observe que um crítico treinado com $N = 128$ pode ser avaliado em qualquer outro tamanho de lote, pois o crítico ótimo $\textrm{pmi}(x, y) + c(x)$ não depende de $N$.

<!--en:d2097037-->
Em todos os tamanhos de lote, o crítico aprendido acompanha o crítico exato a menos de poucos centésimos de nat. A lacuna restante até os $1.96$ nats verdadeiros pertence, portanto, inteiramente ao limite, fechando-se gradualmente à medida que $N$ cresce até que ambos os críticos atinjam cerca de $1.9$ nats em $N = 128$. Observe com atenção o caso $N = 8$: o teto $\ln 8 = 2.08$ já está acima do valor verdadeiro $1.96$, logo a diferença de cerca de $0.55$ nat não se deve a esbarrar no teto. Trata-se da folga de mínimo suave do limite, que a :eqref:`eq_mdl-infonce-smooth-min` prevê em torno de $0.6$ nat. É claro que um par gaussiano escalar oferece uma tarefa fácil ao crítico; em altas dimensões, o erro de aproximação do crítico deixa de ser desprezível e, sem uma verdade de referência conhecida, as duas fontes de erro não podem ser separadas.

<!--en:83445408-->
Sistemas contrastivos como o SimCLR modificam ligeiramente o crítico: normalizam os embeddings $z_x$ e $z_y$ para norma unitária e dividem sua similaridade do cosseno por uma *temperatura* $\tau$, definindo $T(x, y) = \textrm{sim}(z_x, z_y)/\tau$ :cite:`Chen.Kornblith.Norouzi.ea.2020`. A temperatura controla quão nitidamente o softmax separa os candidatos e introduz um segundo teto próprio. Como a similaridade do cosseno pertence a $[-1, 1]$, duas pontuações quaisquer não podem diferir por mais de $2/\tau$, de modo que um crítico de cosseno jamais pode certificar $2/\tau$ nats ou mais, não importa quão grande seja $N$ (Exercício :exref:`ex_mdl-mutual-information-temperature`): isso limita o valor certificado abaixo de $4$ nats em $\tau = 0.5$ e abaixo de $20$ nats em $\tau = 0.1$. Uma temperatura alta pode, portanto, estrangular o limite muito antes do tamanho do lote.

<!--en:25dc3d95-->
Na prática, qual estimador devemos escolher? Para um par de variáveis uni ou bidimensionais que compartilhem no máximo alguns nats, a contagem por vizinhos mais próximos é a ferramenta certa: o KSG ficou a cerca de $0.1$ nat da verdade nesse regime. Para vetores de alta dimensão, nenhum dos estimadores desta seção consegue medir com precisão uma informação mútua elevada, de modo que a pergunta muda de *quanta* informação duas visões compartilham para *pelo menos quanta*. O InfoNCE responde a essa pergunta com confiabilidade: treine-o com tantos negativos quanto a memória permitir e interprete $\log N - \mathcal{L}_{\textrm{NCE}}$ estritamente como um limite inferior. Uma leitura a cerca de um nat de $\log N$ diz apenas que as visões compartilham pelo menos esse valor, enquanto uma leitura baixa pode simplesmente refletir um crítico fraco. Quanto ao DV e ao NWJ, eles não têm uma faixa ideal própria: vários nats abaixo de $\log N$, onde suas estimativas em lote permanecem confiáveis, o InfoNCE é quase tão preciso e muito mais estável; mais acima, seu minilote típico superestima o valor.

<!--en:f5dd1714-->
Por fim, um limite inferior mais apertado não produz automaticamente uma representação melhor. :citet:`Tschannen.Djolonga.Rubenstein.ea.2020` mostraram que o desempenho em tarefas finais correlaciona-se fracamente com a justeza do limite de informação mútua maximizado: limites mais frouxos frequentemente geram representações mais fortes, e escolhas arquiteturais para o codificador e o crítico importam pelo menos tanto quanto a informação estimada. Duas questões fundamentais permanecem, assim, em aberto: como estimar com confiabilidade grandes valores de informação mútua em altas dimensões, e por que maximizar limites variacionais frouxos ainda produz representações tão eficazes.

<!--en:30ac03ff-->
## Resumo

<!--en:b126196d-->
Apenas a partir de amostras finitas, a informação mútua só pode ser medida diretamente quando as variáveis têm baixa dimensão e a informação compartilhada é modesta. Fora desse regime, todo estimador é limitado pelo logaritmo do número de resultados que consegue distinguir: $\log b$ para um histograma com $b$ intervalos, aproximadamente $\log(n/m)$ para contagens de vizinhos mais próximos do KSG (que saturam muito abaixo até mesmo desse teto em altas dimensões) e $O(\log n)$ para qualquer limite inferior livre de distribuição. Os métodos variacionais contornam a estimação de densidades maximizando um limite inferior parametrizado por um decodificador ou por um crítico. O InfoNCE, objetivo de entropia cruzada do aprendizado contrastivo, tem baixa variância e bom comportamento, produzindo aproximadamente $-\log(e^{-I} + 1/N)$ com um crítico exato e jamais excedendo $\log N$ para $N$ candidatos. Donsker–Varadhan e NWJ não têm teto rígido, mas suas estimativas em minilotes permanecem confiáveis apenas alguns nats abaixo de $\log N$. Em nossa referência gaussiana, um crítico aprendido de codificador duplo acompanhou o crítico pmi exato a menos de poucos centésimos de nat, confirmando que a lacuna observada pertencia ao próprio limite. Ainda assim, a justeza de um limite de informação não prevê por si só a qualidade de uma representação aprendida.

<!--en:2294243a-->
## Exercícios

<!--en:11b8af35-->
1. **Caudas pesadas da pmi exponenciada.** ● Seja $(X, Y)$ o par gaussiano com correlação $\rho$, $I = -\tfrac{1}{2}\log(1 - \rho^2)$ e $Q = P_X \otimes P_Y$. Sob $Q$, a média de $e^{\textrm{pmi}}$ vale $1$ para todo $\rho$, embora um par independente típico tenha $e^{\textrm{pmi}}$ próximo de $0$ quando $\rho$ está próximo de $1$.
    1. Mostre que $\mathbb{E}_Q[e^{2\,\textrm{pmi}}] = \int p^2/q = 1/(1 - \rho^2) = e^{2I}$, de modo que $e^{\textrm{pmi}}$ tem variância $e^{2I} - 1$ sob $Q$. *Dica:* o integrando é proporcional a uma densidade gaussiana com matriz de precisão $2\boldsymbol{\Sigma}^{-1} - \mathbf{I}$, em que $\boldsymbol{\Sigma}$ é a covariância do par, e $\det(2\boldsymbol{\Sigma}^{-1} - \mathbf{I}) = 1$.
    1. Uma permutação aleatória de um lote deixa, em média, um $y$ pareado com seu próprio $x$. Mostre que tal ponto fixo acrescenta $e^{\textrm{pmi}}/N$ à média no lote de $e^{\textrm{pmi}}$ sobre os pares permutados, com esperança $e^{2I}/N$: $0.43$, $23$ e $1270$ em $I = 2, 4, 6$ com $N = 128$. Por que `np.roll` evita isso?
    1. Para o crítico NWJ $T^* = 1 + \textrm{pmi}$, mostre que a estimativa em lote tem média $I$ quando os pares desemparelhados são sorteios independentes, e que seu termo de pares desemparelhados tem então variância $(e^{2I} - 1)/N$: desvios padrão de $0.65$, $4.8$ e $36$ nats em $I = 2, 4, 6$ com $N = 128$. Mostre que os pares deslocados $(x_j, y_{j+1})$ da célula produzem a mesma variância para $N \geq 3$, embora termos vizinhos compartilhem uma variável. *Dica:* condicione no par compartilhado.
   :exlabel:`ex_mdl-mi-estimation-heavy-tails`

<!--en:2fb71156-->
1. **Barber–Agakov com um decodificador gaussiano.** Tome o par gaussiano bivariado padrão com correlação $\rho$, cuja informação é $-\tfrac{1}{2}\log(1 - \rho^2)$, e os decodificadores $q(x \mid y) = \mathcal{N}(x; a y, s^2)$ com parâmetros $a \in \mathbb{R}$ e $s^2 > 0$. No limite da :eqref:`eq_mdl-ba_bound`, use a entropia diferencial $h(X) = \tfrac{1}{2}\log(2\pi e)$.
    1. Calcule o lado direito da :eqref:`eq_mdl-ba_bound` em função de $a$ e $s^2$. Maximize-o em relação a ambos os parâmetros e mostre que o máximo é a informação verdadeira.
    1. O texto fixa $s^2 = 1$, que equivale a treinar apenas com o erro quadrático, e encontra o melhor limite $\rho^2/2$. Mostre que sua lacuna em relação à informação verdadeira é $D_{\textrm{KL}}\big(\mathcal{N}(0, 1 - \rho^2) \,\|\, \mathcal{N}(0, 1)\big)$, como afirma a demonstração da proposição. Como essa lacuna se comporta quando $\rho \to 1$?
    1. Seja $\hat{x}(y)$ qualquer preditor de $X$ com erro quadrático médio $D$. Use o decodificador $\mathcal{N}(x; \hat{x}(y), D)$ para mostrar que $I(X; Y) \geq -\tfrac{1}{2}\log D$. Qual é o limite correspondente quando $X \sim \mathcal{N}(0, v)$? Compare-o com a função taxa–distorção gaussiana $R(D) = \tfrac{1}{2}\log(v/D)$ para $D < v$ da :numref:`subsec_mdl-rate-distortion`, a menor informação de que qualquer descrição de $X$ precisa para atingir erro quadrático $D$.
   :exlabel:`ex_mdl-mutual-information-ba-gaussian-decoder`

<!--en:5e54e335-->
1. **Temperatura de um crítico de cosseno.** Sistemas no estilo SimCLR pontuam candidatos com $T(x, y) = s(x, y)/\tau$, em que $s(x, y) = \textrm{sim}(z_x, z_y) \in [-1, 1]$ é uma similaridade do cosseno e $\tau > 0$ é a temperatura. Para uma âncora $x$, escreva $s_j = s(x, y_j)$, com $y_1 = y^+$ sendo o positivo, e seja $\ell$ a perda dentro da esperança da :eqref:`eq_mdl-infonce_def`.
    1. Mostre que $\mathcal{L}_{\textrm{NCE}} \geq \log\big(1 + (N-1)e^{-2/\tau}\big)$ e, portanto, $\hat{I}_{\textrm{NCE}} < 2/\tau$ para todo $N$. Calcule o teto $\log N - \log\big(1 + (N-1)e^{-2/\tau}\big)$ para $N = 4096$ e $\tau \in \{1, 0.5, 0.1\}$ (você deve encontrar cerca de $2.0$, $4.0$ e $8.3$ nats). Quando é a temperatura, e não o tamanho do lote, que limita o valor certificado?
    1. Mostre que $\partial \ell / \partial s_j = p_j/\tau$ para todo negativo $j \geq 2$, em que $p_j$ é a probabilidade softmax do candidato $j$. Expresse $\partial \ell / \partial s_1$ em termos dos $p_j$.
    1. Mostre que $\tau \ell \to \max\{0, \max_{j \geq 2} s_j - s_1\}$ quando $\tau \to 0$, e que

       $$\ell = \log N - \frac{1}{\tau}\Big(s_1 - \frac{1}{N}\sum_{j=1}^N s_j\Big) + O(\tau^{-2}) \quad \textrm{as } \tau \to \infty.$$

       Quais negativos dominam o gradiente em cada limite :cite:`Wang.Liu.2021`?
   :exlabel:`ex_mdl-mutual-information-temperature`

<!--en:87a2d7d2-->
1. **Limites de entropia a partir de amostras.** ● A :numref:`subsec_mdl-mi-distribution-free` enuncia informalmente o teorema de :citet:`McAllester.Stratos.2020` e demonstra uma versão dele para a entropia; este problema refina e aplica essa demonstração. Sorteie uma amostra $S$ de $n$ valores i.i.d. de uma distribuição discreta $p$. O *tipo* de $S$ registra, para cada $i \geq 1$, quantos valores distintos ocorrem exatamente $i$ vezes em $S$; ele esquece quais são esses valores. Seja $B$ uma função do tipo que constitui um limite inferior de confiança para toda distribuição discreta: $P_{S \sim p^n}\big(B \leq H(p)\big) \geq 0.95$ para toda $p$. Seja $\mathcal{T}_0$ o tipo de uma amostra com $n$ valores distintos.
    1. O texto aplica a garantia à distribuição uniforme sobre $n^2$ valores. Mostre que qualquer inteiro $M \geq n^2/1.9$ serve igualmente bem, de modo que $B(\mathcal{T}_0) \leq \log M$. Em quanto isso melhora $2 \log n$?
    1. Seja $p$ uniforme sobre $M = 2^{256}$ valores. Quão grande deve ser $n$ para que $2 \log n$ alcance $H(p)$? O que isso diz sobre medir a entropia de uma chave criptográfica a partir de amostras?
   :exlabel:`ex_mdl-mutual-information-entropy-bounds-samples`

<!--en:f351d130-->
1. **Crítico InfoNCE ótimo.** ● Para uma âncora $x$ e uma sacola $v = (y_1, \ldots, y_N)$ com $y_1 = y^+$, escreva $\ell(x, v) = -\log\big(e^{T(x, y_1)} / \sum_{j=1}^N e^{T(x, y_j)}\big)$, de modo que $\mathcal{L}_{\textrm{NCE}}$ da :eqref:`eq_mdl-infonce_def` seja sua esperança.
    1. Mostre que substituir $T(x, y)$ por $T(x, y) + c(x)$, para qualquer função $c$, deixa $\mathcal{L}_{\textrm{NCE}}$ inalterada.
    1. Embaralhe a sacola para que o positivo ocupe uma posição uniformemente aleatória $J$ e as outras $N - 1$ posições contenham os negativos. Mostre que

       $$P(J = i \mid x, y_1, \ldots, y_N) = \frac{e^{\textrm{pmi}(x, y_i)}}{\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}}.$$

       Use a desigualdade de Gibbs para concluir que todo crítico $T(x, y) = \textrm{pmi}(x, y) + c(x)$ minimiza $\mathcal{L}_{\textrm{NCE}}$.
    1. Para esse crítico, mostre que

       $$\hat{I}_{\textrm{NCE}} = I(X;Y) - \mathbb{E}\left[\log \frac{1}{N}\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}\right].$$

       Use a lei dos grandes números para argumentar que a correção tende a zero quando $N \to \infty$ se $I(X;Y)$ for finita. Avalie a correção por Monte Carlo em $\rho = 0.99$ e $N = 8$, e compare-a com a lacuna entre o valor do crítico exato (cerca de $1.4$) e a verdade ($1.96$) na :numref:`subsec_mdl-infonce-learned-critic`.
    1. A aproximação da :eqref:`eq_mdl-infonce-smooth-min` substitui a parcela dos negativos na média por $1$ e $\textrm{pmi}(x, y^+)$ por $I$. Use a desigualdade de Jensen para mostrar que a primeira substituição reduz a estimativa e a segunda a eleva. Qual das duas prevalece na tabela da :numref:`subsec_mdl-infonce-ceiling`?
   :exlabel:`ex_mdl-mutual-information-optimal-critic`

<!--en:3a1672b5-->
1. **Negativos no lote e a perda simétrica.** As células da :numref:`subsec_mdl-infonce-learned-critic` pontuam todos os $N \times N$ pares de um lote de $N$ pares independentes $(x_i, y_i)$ e usam os elementos fora da diagonal da linha $i$ como negativos da âncora $x_i$.
    1. Mostre que cada linha satisfaz as hipóteses da proposição do InfoNCE: seus candidatos $y_j$, $j \neq i$, são sorteios de $P_Y$ independentes de $(x_i, y_i)$. Conclua que a perda média das linhas $\mathcal{L}$ certifica $I(X; Y) \geq \log N - \mathcal{L}$ em esperança.
    1. As linhas compartilham candidatos, logo suas perdas são dependentes. Isso afeta a validade do limite, a esperança da perda média das linhas ou sua variância?
    1. O CLIP usa a perda simétrica, a média das entropias cruzadas por linha e por coluna. Mostre que ela delimita $I(X; Y)$ da mesma maneira, com o mesmo teto $\log N$.
    1. Um crítico conjunto $T(x, y)$, uma rede aplicada ao par concatenado, exige $N^2$ avaliações da rede para as pontuações de um lote, enquanto o crítico separável $g(x)^\top h(y)$ exige $2N$. Calcule ambas as contagens para os lotes do CLIP de $N = 32{,}768$. Um crítico separável não consegue representar toda função do par. Mostre que a pmi do par gaussiano é separável com embeddings de três dimensões e que duas bastam para o InfoNCE.
   :exlabel:`ex_mdl-mi-estimation-in-batch-negatives`

<!--en:708fe972-->
1. **Amostragem negativa como PMI deslocada.** ● O skip-gram com amostragem negativa, método de treinamento do word2vec, pontua uma palavra central $w$ e uma palavra de contexto $o$ pelo produto interno $s(w, o) = \mathbf{u}_o^\top \mathbf{v}_w$ de seus vetores. Ele aprende a distinguir os pares que ocorrem em um corpus de pares cuja palavra de contexto é uma entre $K$ palavras de ruído sorteadas de uma distribuição $P$. Seja $p(w, o)$ a frequência do par entre todos os pares (centro, contexto) do corpus, com marginais $p(w)$ e $p(o)$. Na média sobre o corpus, a perda é

   $$\ell = -\sum_{w, o} p(w, o) \log \sigma\big(s(w, o)\big) - K \sum_{w} p(w) \sum_{o} P(o) \log \sigma\big(-s(w, o)\big),$$

   em que $\sigma(s) = 1/(1 + e^{-s})$ é a sigmoide. Suponha que os embeddings tenham dimensões suficientes para que cada pontuação $s(w, o)$ possa ser escolhida independentemente.
    1. Mostre que $\ell$ é minimizada em $s^*(w, o) = \log \frac{p(w, o)}{p(w)\, P(o)} - \log K$, que é igual a $\textrm{pmi}(w, o) - \log K$ quando $P$ é a distribuição unigrama $p(o)$ :cite:`Levy.Goldberg.2014`.
    1. O word2vec sorteia palavras de ruído com probabilidade proporcional à sua contagem elevada à potência $0.75$. Mostre que $s^*$ difere então de $\textrm{pmi}(w, o) - \log K$ por um termo que depende apenas de $o$. Para quais palavras de contexto esse termo é negativo? Como ele atua sobre pares de palavras raras, como o “sri lanka” do Exercício :exref:`ex_mdl-mutual-information-rare-pairs` da :numref:`sec_mdl-mutual-information`?
    1. Compare $s^*$ com o crítico InfoNCE ótimo do Exercício :exref:`ex_mdl-mutual-information-optimal-critic`b. Por que a classificação binária da amostragem negativa fixa o termo aditivo que o InfoNCE deixa livre?
   :exlabel:`ex_mdl-mutual-information-negative-sampling-pmi`

<!--en:472046d9-->
1. [extended] **Fase de compressão em pequena escala.** ●● :citet:`Shwartz-Ziv.Tishby.2017` estudaram redes tanh totalmente conectadas de larguras 12-10-7-5-4-3-2 nos $4096$ padrões binários de entrada de $12$ bits. Para cada camada oculta $Z$, eles agruparam a ativação de cada unidade em $30$ intervalos iguais de $[-1, 1]$ e calcularam $I(X;Z)$ e $I(Y;Z)$ a partir dos valores discretizados. A :numref:`subsec_mdl-compression-debate` descreve o debate em torno da fase de compressão por eles relatada.
    1. Seja $X$ uniforme sobre os $4096$ padrões e seja $Z_{\textrm{bin}}$ a camada discretizada de uma rede determinística. Mostre que a estimativa discretizada de $I(X;Z)$ é igual a $H(Z_{\textrm{bin}})$ e nunca excede $\ln 4096 \approx 8.32$ nats. Quando ela diminui durante o treinamento?
    1. Fixe um vetor aleatório $\mathbf{w} \in \mathbb{R}^{12}$ e defina $Y = 1$ quando $\mathbf{w}^\top \mathbf{x}$ superar sua mediana sobre os $4096$ padrões. Treine a rede tanh, com um softmax sobre suas duas unidades de saída, por SGD com perda de entropia cruzada em $85\%$ escolhidos aleatoriamente dos padrões. Trace a trajetória de cada camada oculta no plano de informação $\big(I(X;Z), I(Y;Z)\big)$ ao longo do treinamento.
    1. Repita (b) com unidades ocultas ReLU, agrupando cada unidade em $30$ intervalos iguais entre $0$ e sua maior ativação ao longo da execução.
    1. Registre a fração de unidades tanh com $|z| > 0.99$ durante o treinamento. A queda da estimativa discretizada de $I(X;Z)$ em (b) acompanha essa fração? Quais conclusões sobre compressão sobrevivem à troca de ativação em (c) :cite:`Saxe.Bansal.Dapello.ea.2018`?
   :exlabel:`ex_mdl-mutual-information-compression-phase`

<!--en:3b56af0e-->
[Discussões](https://d2l.discourse.group/t/36866)

<!--en:b7ba163b-->
Estimando a Informação Mútua a partir de Amostras<br>**histogramas e postos · vizinhos mais próximos KSG · teto de McAllester–Stratos · limites DV e NWJ · InfoNCE**

<!--en:1e4be2f8-->
::: {.slide title="Por Que o InfoNCE Reporta no Máximo ln N Nats"}

<!--en:d7d72c48-->
[Motivação: Aprendizado Contrastivo vs. Medição]{.kicker}

<!--en:9b42ab25-->
No aprendizado contrastivo autossupervisionado (SimCLR, CLIP, CPC), uma rede pontua uma visão âncora $x$ contra seu par positivo $y^+$ e $N - 1$ distratores negativos usando a perda de entropia cruzada de $N$ vias $\mathcal{L}_{\textrm{NCE}} \ge 0$:

<!--en:60a85fc3-->
- **O teto $\log N$ do tamanho de lote:** com $N = 128$ candidatos, $\hat{I}_{\textrm{NCE}}$ nunca pode exceder $\ln 128 = 4.85\text{ nats}$, mesmo que as duas visões compartilhem $50\text{ nats}$ de informação: identificar $1$ par entre $128$ candidatos demonstra no máximo $\ln 128\text{ nats}$.

<!--en:585bff34-->
- **Dois paradigmas distintos para MI baseada em amostras:**
  1. **Contagem não paramétrica direta (histogramas e KSG):** conta pontos em intervalos ou caixas adaptativas de vizinhos; precisa em $1\text{--}2$ dimensões para $I$ pequeno, mas falha em altas dimensões.
  2. **Limites inferiores variacionais (Barber–Agakov, DV, NWJ, InfoNCE):** treina um decodificador auxiliar ou crítico $T(x, y)$ para maximizar um limite inferior populacional garantido para $I(X; Y)$.

<!--en:978dc099-->
::: {.slide title="Referência: O Par Gaussiano e Caudas de Exp-PMI"}

<!--en:b5925f69-->
[Verdade de Referência e Razões de Cauda Pesada]{.kicker}

<!--en:4f724dbc-->
Para testar estimadores contra uma verdade exata conhecida, usamos o par gaussiano bivariado padrão $(X, Y)$ com correlação $\rho$, em que $I(X; Y) = -\tfrac12\log(1 - \rho^2)$ e a informação mútua pontual é quadrática:

<!--en:2b0aa803-->
- **Duas identidades fundamentais:** sob sorteios conjuntos $(x, y) \sim P_{X,Y}$, $\mathbb{E}_{P_{X,Y}}[\textrm{pmi}(x, y)] = I(X; Y)$. Sob sorteios independentes $(x, y) \sim P_X \otimes P_Y$ (obtidos deslocando $y$ em um índice), $\mathbb{E}_{P_X \otimes P_Y}[e^{\textrm{pmi}(x, y)}] = 1$, mas sua variância $\textrm{Var}_{P_X \otimes P_Y}(e^{\textrm{pmi}}) = e^{2I} - 1$ explode com $I$.

<!--en:47280868-->
::: {.slide title="Histogramas por Substituição: Dois Vieses Opostos"}

<!--en:0671d19d-->
[Discretização Grosseira vs. Ruído de Amostra Finita]{.kicker}

<!--en:437422dc-->
Particionar cada eixo em $b$ intervalos de mesma largura e aplicar a MI discreta à tabela de frequências empíricas $b \times b$ provoca dois erros opostos além de um teto rígido $\log b$:

<!--en:f5e72409-->
- **Viés negativo de processamento de dados (intervalos largos):** pela DPI, $I(X_{\textrm{bin}}; Y_{\textrm{bin}}) \le I(X; Y)$. Quando a largura do intervalo ($\approx 9/b$) supera a dispersão condicional $\sqrt{1 - \rho^2}$ ($0.14$ em $\rho = 0.99$), a discretização destrói a dependência fina.

<!--en:615253a7-->
- **Viés positivo de amostra finita (intervalos finos):** as frequências empíricas das células flutuam aleatoriamente em torno da independência e, como $D_{\textrm{KL}} \ge 0$, o ruído amostral sempre se disfarça de informação mútua positiva.

<!--en:5f65dd5e-->
::: {.slide title="Sensibilidade a Coordenadas e Agrupamento por Postos"}

<!--en:4c1d16b8-->
[Corrigindo a Distorção da Grade em 1D]{.kicker}

<!--en:7b325718-->
Embora a verdadeira $I(X; Y)$ seja invariante a qualquer bijeção $X \mapsto \phi(X)$, elevar ao cubo $X \mapsto X^3$ estica a amplitude amostral para $\pm 90$ e comprime $90\%$ dos pontos em 2–3 intervalos de mesma largura. Agrupar pelos **postos** ordenados restaura a invariância exata sob aplicações monótonas:

<!--en:99514537-->
**Por que os histogramas param em $d = 2$:** para dois vetores $d$-dimensionais com $b = 10$ intervalos por eixo, a grade conjunta possui $b^{2d} = 10^{2d}$ células ($10^{10}$ células em $d = 5$), deixando quase todas vazias.

<!--en:c9b0ec59-->
::: {.slide title="O Estimador Adaptativo de Vizinhos Mais Próximos KSG"}

<!--en:aed88951-->
[Caixas e Faixas Locais de Chebyshev]{.kicker}

<!--en:3bb72e94-->
O estimador de **Kraskov–Stögbauer–Grassberger (KSG)** substitui grades fixas por caixas locais adaptadas à densidade amostral:

<!--en:290afaf8-->
- **Caixa conjunta de Chebyshev ($\ell_\infty$):** em torno do ponto $i$, encontre a distância $r_i$ até seu $m$-ésimo vizinho mais próximo segundo $\max(\|x - x_i\|_\infty, \|y - y_i\|_\infty)$, englobando uma fração $\approx m/n$ da massa conjunta.

<!--en:3f2ed7be-->
- **Faixas marginais exatamente no mesmo raio $r_i$:** conte os pontos $n_x^{(i)}$ com $\|x_j - x_i\|_\infty < r_i$ e $n_y^{(i)}$ com $\|y_j - y_i\|_\infty < r_i$. Os comprimentos de lado $(2r_i)$ cancelam-se na razão $\frac{m/n}{(n_x/n)(n_y/n)}$.

<!--en:e1539f2e-->
- **Correção de viés via digama ($\psi = \Gamma'/\Gamma$):**
  $$\hat{I}_{\textrm{KSG}} = \psi(m) + \psi(n) - \overline{\psi(n_x + 1) + \psi(n_y + 1)}$$

<!--en:ee13d3f0-->
::: {.slide title="Implementando o KSG e Provando Seu Teto Amostral"}

<!--en:300be232-->
[Limite Superior Exato via Digama]{.kicker}

<!--en:55b636e2-->
Como todo ponto estritamente interior à caixa conjunta $\ell_\infty$ de meia-largura $r_i$ satisfaz tanto $\|x_j - x_i\|_\infty < r_i$ quanto $\|y_j - y_i\|_\infty < r_i$, ambas as faixas marginais contêm pelo menos $m - 1$ pontos ($n_x^{(i)}, n_y^{(i)} \ge m - 1$). Como $\psi$ é crescente:

<!--en:fbdc1711-->
::: {.slide title="Por Que o KSG Falha em Dimensões Mais Altas"}

<!--en:faecdb0d-->
[A Maldição da Dimensionalidade]{.kicker}

<!--en:c118d7e9-->
Em $d$ cópias independentes do par gaussiano com $\rho = 0.9$ (com $I = 0.830\,d\text{ nats}$ verdadeira), o KSG ($n = 2{,}000, m = 5$) é preciso para $d \le 2$, mas estagna abaixo de $3\text{ nats}$ para $d \ge 8$, bem abaixo de seu teto amostral de $6.09$ nats:

<!--en:12cab317-->
- **Falha geométrica da constância local:** capturar uma fração $m/n = 0.0025$ das amostras em $2d$ dimensões requer uma caixa cobrindo $(m/n)^{1/(2d)}$ de cada eixo ($5\%$ em $d = 1$, saltando para $83\%$ em $d = 16$), borrando a faixa condicional de $7\%$ de largura.

<!--en:356ffa82-->
::: {.slide title="O Limite Livre de Distribuição de McAllester–Stratos"}

<!--en:14a43fd0-->
[Demonstração por Colisão em Quatro Passos]{.kicker}

<!--en:689079ad-->
- **Teorema (McAllester & Stratos, 2020):** qualquer estimador livre de distribuição $B(S_n)$ que satisfaça $\Pr(B(S_n) \le I(X; Y)) \ge 0.95$ para todas as distribuições é limitado a $\mathcal{O}(\log n)$ ($\approx 2\log n$).

<!--en:79f1042f-->
- **Demonstração por colisão do aniversário:** em $M = n^2$ símbolos uniformes ($H = 2\log n$), todos os $n$ sorteios são distintos com probabilidade $> 1/2$, forçando qualquer limite invariante a rótulos a produzir $\le 2\log n$ em *toda* amostra sem colisões.

<!--en:5d05a658-->
::: {.slide title="Resolvendo o Debate da Compressão em Redes Profundas"}

<!--en:020fa673-->
[O Que Ativações Discretizadas Realmente Medem]{.kicker}

<!--en:937cfdc7-->
Em uma rede determinística, ativações discretizadas $Z_{\textrm{bin}} = f_{\textrm{bin}}(X)$ têm $H(Z_{\textrm{bin}} \mid X) = 0$, logo:

<!--en:15f5eaac-->
- **Saturação vs. MI verdadeira:** conforme os pesos crescem, $\tanh(z)$ satura perto de $\pm 1$, concentrando as entradas nos dois intervalos extremos do histograma e reduzindo $H(Z_{\textrm{bin}})$, enquanto a ReLU não satura e a verdadeira $I(X; Z)$ não discretizada jamais cai.

<!--en:01a363c9-->
::: {.slide title="Limites Inferiores Variacionais: Estimação como Otimização"}

<!--en:6c9fd280-->
[Arcabouço Unificado de Poole et al.]{.kicker}

<!--en:71c5bb24-->
- **Barber–Agakov (BA):** usa um decodificador normalizado $q(x \mid y)$ para certificar $I(X; Y) \ge H(X) + \mathbb{E}[\log q(x \mid y)]$.

<!--en:50c3fec2-->
- **Donsker–Varadhan (DV / MINE) e NWJ:** usam um crítico escalar irrestrito $T(x, y)$ ($T^* = \textrm{pmi} + c$), mas sofrem com $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$.

<!--en:954b9516-->
- **InfoNCE (contrastivo):** normaliza $e^{T(x,y)}$ entre $N$ candidatos no lote, trocando um teto suave $\log N$ por baixa variância.

<!--en:bd6925d3-->
::: {.slide title="O Limite Variacional com Decodificador de Barber–Agakov"}

<!--en:b5b5ead6-->
[A Reconstrução Certifica Informação]{.kicker}

<!--en:1285afb2-->
Substituir a distribuição a posteriori verdadeira desconhecida $p(x \mid y)$ em $I(X; Y) = H(X) - H(X \mid Y) = H(X) + \mathbb{E}[\log p(x \mid y)]$ por qualquer decodificador tratável $q(x \mid y)$ produz o **limite de Barber–Agakov** (2003):

<!--en:87f96f56-->
- **Folga exata:** subtrair o limite de $I(X; Y)$ deixa $\mathbb{E}_{y \sim P_Y}\big[D_{\textrm{KL}}(p(\cdot \mid y) \,\|\, q(\cdot \mid y))\big] \ge 0$, que se anula se e somente se $q(x \mid y) = p(x \mid y)$.

<!--en:8f9bf1c3-->
- **Penalidade de um decodificador MSE de variância fixa:** em nosso par gaussiano de variância unitária ($h(X) = \tfrac12\log(2\pi e)$), um decodificador gaussiano de variância fixa $q(x \mid y) = \mathcal{N}(x; ay, 1)$ certifica $\tfrac12 - \tfrac12\mathbb{E}[(X - aY)^2] = \rho^2/2$ em $a^* = \rho$, capturando apenas $0.405$ de $0.830\text{ nats}$ em $\rho = 0.9$ e jamais excedendo $0.5\text{ nats}$ quando $\rho \to 1$.

<!--en:79749cb0-->
::: {.slide title="O Limite com Crítico de Donsker–Varadhan (DV) e MINE"}

<!--en:d9005362-->
[Inclinação Exponencial Sem H(X)]{.kicker}

<!--en:081c4f12-->
Com a densidade inclinada $\tilde{q}(x) = q(x)e^{T(x)} / Z$ ($Z = \mathbb{E}_Q[e^T]$), a lacuna de DV é igual a $D_{\textrm{KL}}(P \| \tilde{Q}) \ge 0$:

<!--en:6d44a99d-->
- **Especialização MINE:** escolher $P = P_{X,Y}$ e $Q = P_X \otimes P_Y$ atinge $I(X; Y)$ em $T^*(x, y) = \textrm{pmi}(x, y) + c$.

<!--en:a920a910-->
- **Linearização NWJ:** aplicar $\log Z \le Z/e$ fornece $\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$ (não viesado em minilotes, exato em $T^* = 1 + \textrm{pmi}$).

<!--en:8019bfb7-->
::: {.slide title="O Limite NWJ: Estimativas Não Viesadas em Lotes"}

<!--en:c65e3e4e-->
[Linearizando o Logaritmo]{.kicker}

<!--en:32e320ee-->
Em Donsker–Varadhan, o logaritmo externo em $-\log \mathbb{E}_Q[e^T]$ torna as estimativas em minilotes $\overline{T} - \log \overline{e^T}$ **viesadas para cima** (pela desigualdade de Jensen, $\mathbb{E}[\log \overline{e^T}] < \log \mathbb{E}[e^T]$). Aplicar a desigualdade da tangente $\log Z \le Z/e$ (exata em $Z = e$) lineariza o segundo termo no **limite NWJ** (Nguyen, Wainwright & Jordan, 2010):

<!--en:6cec4214-->
- **Conexão com a dualidade de $f$-GAN da §{sec_mdl-divergences-distances}:** escrever $e^{-1}\mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ mostra que o NWJ é identicamente o limite com crítico de Fenchel–Young $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ para $f(u) = u\log u$ ($f^*(t) = e^{t-1}$).

<!--en:94f2410a-->
- **Constante aditiva fixada:** ao contrário do DV, deslocar $T$ altera $\log Z - Z/e$; o NWJ atinge a igualdade $I(X; Y)$ unicamente em $T^*(x, y) = 1 + \textrm{pmi}(x, y)$ (em que $Z = \mathbb{E}_Q[e^{1+\textrm{pmi}}] = e$).

<!--en:9098c598-->
- **Não viesado, porém de cauda pesada:** como nenhum $\log$ envolve a esperança, médias em minilotes do NWJ são estritamente não viesadas, mas sofrem com a variância explosiva $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$.

<!--en:b9391a22-->
::: {.slide title="InfoNCE: Recuperação Contrastiva como Limite de MI"}

<!--en:1f2858b1-->
[Classificação Softmax no Lote]{.kicker}

<!--en:d678f137-->
Em vez de tomar a média de uma exponencial não normalizada $e^{T(x, y)}$, o **InfoNCE** (van den Oord et al., 2018) normaliza $e^{T}$ *dentro* de uma sacola de $N$ candidatos: um par positivo $y_1 = y^+$ sorteado de $p(y \mid x)$ e $N - 1$ negativos $y_{2:N}$ sorteados i.i.d. de $P_Y$:

<!--en:1a3b8aba-->
- **Perda contrastiva de entropia cruzada:**
  $$\mathcal{L}_{\textrm{NCE}} = -\mathbb{E}\!\left[\log\frac{e^{T(x, y^+)}}{e^{T(x, y^+)} + \sum_{j=2}^N e^{T(x, y_j)}}\right]$$

<!--en:794ad171-->
- **Limite inferior de informação mútua:**
  $$\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}} \le I(X; Y)$$

<!--en:af61d567-->
- O softmax autonormalizado mantém cada termo do lote no máximo em $\log N$ (a razão $\gamma$ pertence a $(0, N]$).

<!--en:db2612d9-->
::: {.slide title="Demonstração em Três Passos do Limite Inferior InfoNCE"}

<!--en:a7e0578e-->
[Barber–Agakov em uma Sacola de N Candidatos]{.kicker}

<!--en:9fc3e11d-->
Para uma sacola $V = (Y_1, \ldots, Y_N)$ com $Y_1 = Y^+$ e $Y_{2:N} \sim P_Y^{\otimes(N-1)}$:

<!--en:c209660c-->
- **Por que funciona:** negativos independentes acrescentam zero MI ($I(X; V) = I(X; Y_1)$) e, pela simetria de permutação de $p(v) = \prod_j p_Y(y_j)$, $q(v \mid x) = p(v)\frac{N e^{T(x,y_1)}}{\sum_j e^{T(x,y_j)}}$ tem integral igual a $1$.

<!--en:f0e73911-->
::: {.slide title="Por Que o InfoNCE Curva-se Suavemente Abaixo do Teto ln N"}

<!--en:d921038d-->
[Análise da Folga com Crítico Exato]{.kicker}

<!--en:143db7f7-->
O InfoNCE é minimizado por qualquer crítico $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$. Substituir $T = \textrm{pmi}$ em $\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}}$ revela sua folga populacional exata:

<!--en:2d9cb14c-->
- **Aproximação de mínimo suave:** na média do denominador, os $N - 1$ negativos independentes têm cada um esperança $\mathbb{E}[e^{\textrm{pmi}(x, y_j)}] = 1$, enquanto um par positivo típico contribui com $\frac{1}{N}e^{\textrm{pmi}(x, y^+)} \approx \frac{e^I}{N}$:
  $$\hat{I}_{\textrm{NCE}} \approx I - \log\!\left(1 + \frac{e^I}{N}\right) = -\log\!\left(e^{-I} + \frac{1}{N}\right)$$

<!--en:fdc89362-->
- **Por que o InfoNCE curva-se cedo:** exatamente em $I = \log N$ (em que $e^I/N = 1$), o positivo e os $N-1$ negativos contribuem igualmente para o denominador, deixando $\hat{I}_{\textrm{NCE}} \approx \log N - \ln 2$ (ficando $0.69\text{ nats}$ abaixo do teto).

<!--en:aa01da40-->
::: {.slide title="Simulando o Teto Suave do InfoNCE para Vários N"}

<!--en:4e179240-->
[Tamanhos de Lote N = 16, 128, 1024]{.kicker}

<!--en:e3975872-->
Variar a verdadeira $I(X; Y) \in [0.25, 7]$ com o crítico exato $T^* = \textrm{pmi}$ para $N \in \{16, 128, 1024\}$ confirma que todas as curvas seguem o mínimo suave $-\log(e^{-I} + 1/N)$ a menos de $0.1\text{ nat}$:

<!--en:a2e2ab40-->
::: {.slide title="Lotes Carentes vs. Premiados nos Limites DV e NWJ"}

<!--en:2e4ca39f-->
[Por Que Críticos Não Normalizados Explodem Acima de ln N]{.kicker}

<!--en:183fb29f-->
- **Loteria dos pares raros sob $P_X \otimes P_Y$:** um par plausível ($\textrm{pmi} \approx I$, peso $e^I$) ocorre ao acaso com probabilidade $\sim e^{-I}$, de modo que um lote de $N$ negativos observa em média $N e^{-I}$ acertos.

<!--en:44682e3d-->
- **Lotes carentes vs. premiados ($I > \log N \implies N e^{-I} < 1$):** a maioria dos lotes fica *carente* ($\overline{e^{\textrm{pmi}}} \ll 1$), fazendo DV e NWJ ultrapassarem $I$ drasticamente, enquanto raros lotes *premiados* explodem com desvio padrão $\sqrt{(e^{2I}-1)/N}$.

<!--en:ac57db4d-->
::: {.slide title="Comparando DV, NWJ e InfoNCE com Críticos Exatos"}

<!--en:acdaadf7-->
[Experimento de Quartis em 200 Lotes]{.kicker}

<!--en:fb8067ed-->
Avaliar $200$ lotes de tamanho $N = 128$ com críticos exatos mostra DV e NWJ desestabilizando-se assim que $I > 3$, enquanto o InfoNCE mantém amplitude interquartil abaixo de $0.1\text{ nat}$:

<!--en:eef09ce0-->
::: {.slide title="Comparando DV, NWJ e InfoNCE com Críticos Exatos (cont.)"}

<!--en:acdaadf7-2-->
[Experimento de Quartis em 200 Lotes]{.kicker}

<!--en:d4e3693a-->
As medianas e amplitudes interquartis por trás do gráfico; as duas últimas colunas trazem a fração de lotes cujos pares desemparelhados têm média $e^{\textrm{pmi}} < 0.1$ e a fração que contém um par desemparelhado com $e^{\textrm{pmi}} \ge N$:

<!--en:1b9f5953-->
::: {.slide title="Treinando um Crítico Contrastivo de Codificador Duplo"}

<!--en:1fab1f24-->
[Arquitetura Separável por Produto Interno]{.kicker}

<!--en:cdae6b2b-->
Na prática, $\textrm{pmi}(x, y)$ é desconhecida. Sistemas como SimCLR e CLIP treinam um **crítico separável de codificador duplo** $T(x, y) = g(x)^\top h(y)$ com embeddings $g, h : \mathcal{X} \to \mathbb{R}^d$, calculando todas as $N \times N$ pontuações no lote por meio de um único produto matricial ($2N$ passagens do codificador em vez de $N^2$):

<!--en:2dee848c-->
::: {.slide title="Treinando um Crítico Contrastivo de Codificador Duplo (cont.)"}

<!--en:1fab1f24-2-->
[Arquitetura Separável por Produto Interno]{.kicker}

<!--en:aa1701de-->
::: {.slide title="Treinando o Crítico de Codificador Duplo com InfoNCE"}

<!--en:1fab1f24-3-->
[Arquitetura Separável por Produto Interno]{.kicker}

<!--en:7093700e-->
::: {.slide title="Separando o Erro do Crítico da Folga do Limite"}

<!--en:2fd8f035-->
[Crítico Aprendido vs. Exato em Vários Tamanhos de Lote]{.kicker}

<!--en:25e9cd56-->
Avaliar nosso crítico treinado de codificador duplo ao lado do crítico exato $\textrm{pmi}$ em lotes retidos para $\rho = 0.99$ ($I = 1.96\text{ nats}$) separa o erro de aproximação da rede da folga do limite:

<!--en:3be28ea1-->
- **Folga do limite vs. teto de temperatura:** o crítico aprendido coincide com o crítico exato a menos de $0.02\text{ nats}$ em todo $N$, provando que a leitura de $\approx 1.4\text{ nat}$ em $N = 8$ ($\ln 8 = 2.08 > 1.96$) é pura folga de mínimo suave. Além disso, para a similaridade do cosseno $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau \in [-1/\tau, 1/\tau]$, a diferença entre pontuações é de no máximo $2/\tau$, impondo um segundo teto $\hat{I}_{\textrm{NCE}} < 2/\tau$.

<!--en:70827540-->
::: {.slide title="Diretrizes Práticas para Estimação e Aprendizado de MI"}

<!--en:d0ed0cf6-->
[Quando Contar vs. Quando Delimitar]{.kicker}

<!--en:71d4d3a1-->
Como escolher e interpretar um estimador de informação mútua em pesquisa e engenharia?

<!--en:f3a9c78a-->
- **Baixa dimensão ($d \le 2$) e dependência moderada ($I \lesssim 4\text{ nats}$):** use **vizinhos mais próximos KSG** (ou histogramas de postos em 1D) para medição não paramétrica direta e sem ajuste de hiperparâmetros com precisão de $\sim 0.1\text{ nat}$.

<!--en:cd60349d-->
- **Representações de alta dimensão ($d \gg 2$):** a estimação direta é impossível devido à barreira $\mathcal{O}(\log n)$ de McAllester–Stratos e ao crescimento exponencial das caixas. Use **InfoNCE** com grandes conjuntos de negativos $N$ e interprete $\log N - \mathcal{L}_{\textrm{NCE}}$ estritamente como um limite inferior certificado.

<!--en:254624b7-->
- **Evite críticos exponenciais não normalizados (DV / NWJ) quando $I \gtrsim \log N - 2$:** sua aparente capacidade de reportar valores acima de $\log N$ em minilotes é um artefato do viés positivo de lotes carentes e do desvio padrão $\mathcal{O}(e^I/\sqrt{N})$.

<!--en:e33d50bc-->
- **Mais MI nem sempre significa melhor representação (Tschannen et al., 2020):** a acurácia em sondagem linear posterior depende fortemente dos vieses indutivos do codificador e da temperatura $\tau$ do crítico, frequentemente atingindo o pico sob limites de MI mais frouxos.

<!--en:1b461429-->
::: {.slide title="Teste de Conceitos: KSG, Temperatura e Folga do Limite"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:75b69e39-->
Teste seu domínio sobre estimação de informação mútua e limites contrastivos:

<!--en:27ccffbc-->
1. **KSG em cópias determinísticas:** você executa o KSG com $m = 5$ vizinhos em $n = 2{,}000$ amostras de um par contínuo no qual $Y = X \sim \mathcal{N}(0, 1)$ (com $I(X; Y) = \infty$ verdadeira). Qual valor numérico o KSG retorna e por quê?

<!--en:cbcd1e13-->
2. **Teto de temperatura no cosseno:** no SimCLR com tamanho de lote $N = 256$ e crítico de cosseno $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau$ em que $\mathrm{sim} \in [-1, 1]$, qual é o maior $\hat{I}_{\textrm{NCE}}$ possível com um crítico irrestrito versus na temperatura $\tau = 0.5$?

<!--en:929db1fa-->
3. **Diagnosticando uma diferença contrastiva:** em um conjunto de dados com $I(X; Y) = 1.96\text{ nats}$ verdadeira, seu crítico InfoNCE treinado em $N = 8$ ($\ln 8 = 2.08\text{ nats}$) reporta $\hat{I}_{\textrm{NCE}} = 1.40\text{ nats}$. Por que ele fica $0.56\text{ nats}$ abaixo mesmo sendo $\ln 8 > 1.96$?

<!--en:bcce5d29-->
::: {.slide title="Teste de Conceitos: KSG, Temperatura e Folga do Limite (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:87a3618e-->
1. **Teto do KSG:** quando $Y = X$, a distância conjunta de Chebyshev iguala a distância marginal, de modo que cada faixa marginal contém apenas os $m - 1 = 4$ pontos interiores à caixa, retornando $\psi(2000) - \psi(5) = 6.09\text{ nats} \approx \ln(400)$.

<!--en:b6c0abeb-->
2. **Teto de temperatura vs. teto do lote:** um crítico irrestrito é limitado a $\ln 256 = 5.55\text{ nats}$. Com $\mathrm{sim} \in [-1, 1]$ e $\tau = 0.5$, as pontuações diferem no máximo em $2/\tau = 4$, logo $\mathcal{L}_{\textrm{NCE}} \ge \ln(1 + 255 e^{-4}) = 1.74$ e $\hat{I}_{\textrm{NCE}} \le 5.55 - 1.74 = 3.81 < 2/\tau = 4\text{ nats}$ (a temperatura restringe antes do tamanho do lote).

<!--en:0c20f6ff-->
3. **Folga do mínimo suave:** mesmo com o crítico exato $T^* = \textrm{pmi}$, o positivo figura dentro de seu próprio denominador ao lado de $N-1$ negativos com média $1$, produzindo $-\ln(e^{-1.96} + 1/8) = 1.33\text{ nats}$; a diferença é folga intrínseca do limite, não falha do crítico.

<!--en:a6666aae-->
::: {.slide title="Resumo: Estimadores e Limites de Informação Mútua"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:309ab664-->
| Estimador / limite | Fórmula matemática | Teto / escala de variância | Melhor regime e principal armadilha |

<!--en:5b7ce624-->
| **Histograma / postos** | $\sum_{i,j} \hat{p}_{ij}\log\frac{\hat{p}_{ij}}{\hat{p}_i\hat{p}_j}$ em grade $b \times b$ | $\le \log b$; $b^{2d}$ células em $\mathbb{R}^{2d}$ | Histogramas de postos em 1D são invariantes a coordenadas; falha para $d > 2$ |

<!--en:cb0a793c-->
| **Vizinhos KSG** | $\psi(m) + \psi(n) - \overline{\psi(n_x+1) + \psi(n_y+1)}$ | $\le \psi(n) - \psi(m) \approx \log(n/m)$ | Padrão-ouro para $d \le 2$; caixas cobrem $(m/n)^{1/(2d)}$ e falham para $d$ alto |

<!--en:57adffc5-->
| **McAllester–Stratos** | Qualquer limite inferior de 95% livre de distribuição $B(S_n)$ | $B(S_n) \le \mathcal{O}(\log n)$ ($\approx 2\log n$) | Prova ser impossível certificar $I$ alto sem hipóteses de modelo |

<!--en:b34f0b35-->
| **Barber–Agakov** | $H(X) + \mathbb{E}_{P_{X,Y}}[\log q(x \mid y)]$ | Folga $\mathbb{E}_y[D_{\textrm{KL}}(p(\cdot\mid y) \| q(\cdot\mid y))]$ | Certifica $I \ge \log k - L$ para classificadores; exige $H(X)$ conhecida |

<!--en:7ca6d38b-->
| **DV (MINE) e NWJ** | $\mathbb{E}_P[T] - \log \mathbb{E}_Q[e^T]$; $\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$ | Sem teto, mas $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I}-1$ | Minilotes carentes superestimam drasticamente sempre que $I \gtrsim \log N$ |

<!--en:13837ea8-->
| **InfoNCE** | $\log N + \mathbb{E}\big[\log\frac{e^{T(x,y^+)}}{\sum_{j=1}^N e^{T(x,y_j)}}\big]$ | $\le \min(\log N, 2/\tau)$; $\approx -\log(e^{-I}+1/N)$ | Base de baixa variância do SimCLR/CLIP; satura suavemente em $\log N$ |

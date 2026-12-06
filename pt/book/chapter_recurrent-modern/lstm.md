<!--en:6a1d8dc7-->
# Redes Recorrentes com Portas

<!--en:9be19792-->
A rede recorrente simples da :numref:`sec_rnn-scratch` gera palavras e pontuação reconhecíveis, mas sua gramática se desfaz após mais do que poucas palavras. Considere prever o verbo após *“the keys to the cabinet in the hall”*: escolher *“are”* em vez de *“is”* exige lembrar que *“keys”*, 30 caracteres atrás, está no plural. Como uma RNN simples sobrescreve todo o seu estado a cada passo por meio da mesma matriz recorrente e da não linearidade $\tanh$, tanto o sinal direto quanto o gradiente reverso decaem rapidamente ao longo de dezenas de passos. Como uma rede recorrente pode reter o que leu por centenas de passos?

<!--en:627e119b-->
A solução introduzida no final da década de 1990 consiste em permitir que a rede decida, unidade por unidade e passo a passo, que fração de seu estado manter por meio de uma *porta*: um vetor de valores em $(0, 1)$ calculado a partir da entrada atual e do estado anterior. Uma unidade cuja porta permanece próxima de $1$ transmite tanto o conteúdo armazenado quanto o gradiente reverso através do passo praticamente sem alteração. A seguir, construímos as duas arquiteturas clássicas com portas, a memória de longo e curto prazo (LSTM) e a unidade recorrente com portas (GRU), e as avaliamos na recuperação sintética com atraso e no benchmark WikiText-103 em nível de bytes do :numref:`chap_transformers`. Embora as portas resolvam a retenção de longo alcance, sua dependência em relação ao estado anterior ainda impõe treinamento sequencial passo a passo; a :numref:`sec_linear-recurrence` remove esse gargalo.

<!--en:7ccd7d65-->
Ao longo deste capítulo, escrevemos as equações para uma única sequência usando vetores-coluna, enquanto o código processa minilotes de sequências com vetores-linha.

<!--en:b19401fc-->
## Portas

<!--en:609da68f-->
### Desvanecimento de Gradientes

<!--en:3c9e608e-->
Recorde da :numref:`subsec_bptt_analysis` como os gradientes se propagam através de uma RNN simples com estado oculto $\mathbf{h}_t \in \mathbb{R}^d$:

<!--en:eb3d6908-->
Uma perturbação em $\mathbf{h}_{t-k}$ chega a $\mathbf{h}_t$ multiplicada por uma cadeia de $k$ jacobianos de passo $\mathbf{J}_s = \textrm{diag}(1 - \mathbf{h}_s^2)\,\mathbf{W}_\textrm{hh}$:

<!--en:4eb7b466-->
Para uma única unidade escalar, cada fator é $w(1 - h_s^2)$, de módulo no máximo $|w|$. Quando $|w| < 1$, o produto encolhe pelo menos tão rápido quanto $|w|^k$ (em $w = 0.9$, cai para cerca de $4\%$ após 30 passos e $\le 0.003\%$ após 100 passos).

<!--en:71d5728c-->
Para uma matriz $\mathbf{W}_\textrm{hh}$, se seu maior valor singular estiver abaixo de $1$, cada fator contrai qualquer vetor e o produto necessariamente se anula. Ao longo de muitos passos, potências matriciais escalam como $\rho^k$, em que o *raio espectral* $\rho$ (o maior módulo de autovalor) satisfaz $\rho \le \|\mathbf{W}_\textrm{hh}\|_2$. Se $\rho \approx 1$ e o estado permanecer pequeno de modo que $\tanh$ seja quase linear, componentes ao longo dos autovetores dominantes podem sobreviver por muitos passos — um regime limítrofe que observaremos em nossos experimentos a seguir. Longe de $\rho \approx 1$, os gradientes ou explodem (o que o corte de gradiente pode limitar) ou desvanecem (o que nenhum reescalonamento posterior consegue recuperar).

<!--en:f1168068-->
### Uma Memória Aditiva

<!--en:a28f9280-->
A recorrência mais simples com jacobiano unitário é uma soma acumulada pura, $c_t = c_{t-1} + x_t$, para a qual $\partial c_t / \partial c_{t-k} = 1$ em qualquer defasagem $k$. Entretanto, uma soma não ponderada nunca esquece: todas as entradas passadas permanecem superpostas com peso igual, e a variância do estado cresce com o comprimento da sequência.

<!--en:e095d906-->
### Portas como Decaimento Aprendido

<!--en:a7a5ccc1-->
Para reter entradas relevantes enquanto descarta as irrelevantes, deixamos a rede escolher a cada passo uma fração de retenção $f_t \in (0, 1)$ e uma fração de entrada $i_t \in (0, 1)$ multiplicando o novo conteúdo candidato $\tilde{c}_t$:

<!--en:d2da23ff-->
Ao longo do caminho direto da memória, a derivada em $k$ passos é o produto das frações retidas, $\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s$. Com uma fração de retenção constante $f$, um valor armazenado decai como $f^k$ com uma *meia-vida* de $\ln 2 / \ln(1/f)$ passos: cerca de 7 passos em $f = 0.9$, 69 em $f = 0.99$ e 693 em $f = 0.999$. Fazer $f_t \to 1$ preserva indefinidamente um valor e seu gradiente; fazer $f_t \to 0$ limpa a célula em um único passo.

<!--en:54b03ac8-->
Em uma camada de largura $d$, a memória torna-se um vetor $\mathbf{c}_t \in \mathbb{R}^d$ acompanhado de um estado oculto exposto $\mathbf{h}_t \in \mathbb{R}^d$. Cada *porta* calcula um vetor em $(0, 1)^d$ por meio de uma camada sigmoide que lê a entrada atual $\mathbf{x}_t$ e a saída anterior $\mathbf{h}_{t-1}$:

<!--en:06da2577-->
Diferentemente de uma RNN simples, que multiplica todo o estado por uma matriz densa $\mathbf{W}_\textrm{hh}$ e aplica $\tanh$ a cada passo, a memória com portas atualiza cada coordenada por multiplicação elemento a elemento com seu próprio fator aprendido $f_{t,j} \in (0, 1)$. Como $f_{t,j} \le 1$, os gradientes ao longo do caminho direto da memória não podem explodir, e manter $f_{t,j}$ próximo de $1$ impede que eles desvaneçam.

<!--en:dba65260-->
Restam dois detalhes práticos. Primeiro, enquanto $f_t \approx 1$, escritas repetidas ainda podem fazer crescer o valor armazenado $c_t$; por isso, a LSTM aplica uma $\tanh$ ao ler $\mathbf{c}_t$ para $\mathbf{h}_t$. Segundo, sob inicialização com viés zero, portas sigmoides começam perto de $\sigma(0) = 1/2$ (meia-vida de um único passo), de modo que uma rede com portas consegue representar memórias longas, mas não começa com elas por padrão.

<!--en:0deed749-->
## Memória de Longo e Curto Prazo

<!--en:bb7e7fd6-->
### A Célula de Memória

<!--en:ad235184-->
A *memória de longo e curto prazo* (LSTM) de :citet:`Hochreiter.Schmidhuber.1997`, acrescida da porta de esquecimento de :citet:`Gers.Schmidhuber.Cummins.2000`, constrói uma camada recorrente em torno da :eqref:`eq_lstm-gated-sum`. Ela mantém dois vetores de largura $d$: uma *célula de memória* interna $\mathbf{c}_t$, evoluída puramente por portas elemento a elemento e adição, e um *estado oculto* exposto $\mathbf{h}_t$, que fornece às camadas subsequentes e às portas do passo seguinte uma visão filtrada e comprimida de $\mathbf{c}_t$.

<!--en:f0a5121d-->
Três portas sigmoides, a *porta de entrada* $\mathbf{i}_t$, a *porta de esquecimento* $\mathbf{f}_t$ e a *porta de saída* $\mathbf{o}_t$, controlam o acesso à célula:

<!--en:999ac456-->
Uma quarta projeção com ativação $\tanh$ propõe o *nó de entrada* candidato $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc} \mathbf{x}_t + \mathbf{W}_\textrm{hc} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{c})$. A célula e o estado oculto são então atualizados por multiplicação elemento a elemento ($\odot$):

<!--en:3702a3c0-->
Separar $\mathbf{c}_t$ de $\mathbf{h}_t$ permite que uma unidade guarde informação silenciosamente até que ela seja necessária: por exemplo, se $c_{t-1} = 0.8$ com $f_t = 0.95$, $i_t = 0.1$, $\tilde{c}_t = -0.5$ e $o_t = 0.2$, a célula permanece em $c_t = 0.71$ enquanto expõe apenas $h_t = 0.2\tanh(0.71) = 0.12$ (:numref:`fig_lstm_cell`).

<!--en:625da204-->
![A célula de memória da LSTM. A saída anterior $\mathbf{h}_{t-1}$ e a entrada $\mathbf{x}_t$ alimentam quatro camadas: três portas sigmoides e um nó de entrada $\tanh$. A célula $\mathbf{c}_t$ é atualizada aditivamente, escalonada pela porta de esquecimento, e a porta de saída controla o que o restante da rede vê.](../img/mdl-modernrnn-lstm-cell.svg)

<!--en:4d172920-->
Tratando as portas como fixas, o jacobiano direto célula a célula $\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1}$ é simplesmente $\textrm{diag}(\mathbf{f}_t)$ (o trilho superior na :numref:`fig_lstm_cell`). A derivada completa também inclui termos indiretos através de $\mathbf{h}_{t-1}$ e das portas, mas o trilho da célula oferece uma via expressa sem atenuação sempre que $\mathbf{f}_t$ permanece próximo de $1$.

<!--en:869d223f-->
### Implementação

<!--en:4ca59599-->
Como $\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ e $\mathbf{o}_t$ leem todos $(\mathbf{x}_t, \mathbf{h}_{t-1})$, empilhamos seus pesos em duas matrizes $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ e $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$, calculamos uma única multiplicação matricial por entrada e dividimos o resultado em quatro partes.

<!--en:a75d2644-->
Para verificar que `LSTMScratch` calcula exatamente a mesma recorrência que a camada LSTM do framework, copiamos os pesos da biblioteca para nossa classe e comparamos as saídas em um lote aleatório.

<!--en:3ac15281-->
A camada de biblioteca é a `nn.LSTM` fundida.

<!--en:3797f97c-->
A camada de biblioteca é `nnx.LSTMCell`.

<!--en:43ceb982-->
As saídas coincidem até o erro de arredondamento em float32 ($\sim 10^{-7}$), de modo que usamos daqui em diante as camadas fundidas mais rápidas da biblioteca.

<!--en:dbaace24-->
## Unidades Recorrentes com Portas

<!--en:a636cbdc-->
Uma camada com portas realmente precisa de dois vetores de estado e três portas? A *unidade recorrente com portas* (GRU) de :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` funde a célula e o estado oculto em um único vetor $\mathbf{h}_t$ controlado por apenas duas portas (uma *porta de redefinição* $\mathbf{r}_t$ e uma *porta de atualização* $\mathbf{z}_t$), igualando a LSTM em muitas tarefas de sequência :cite:`Chung.Gulcehre.Cho.ea.2014`:

<!--en:dbe59dd3-->
A porta de redefinição filtra quanto de $\mathbf{h}_{t-1}$ entra no *estado candidato* proposto:

<!--en:2cd76dc6-->
A porta de atualização $\mathbf{z}_t$ interpola então convexamente entre o estado antigo e o candidato:

<!--en:db300ba9-->
A :eqref:`gru_H` corresponde à soma controlada por portas da :eqref:`eq_lstm-gated-sum` com portas acopladas de esquecimento e entrada ($f_t = z_t, i_t = 1 - z_t$). Como cada coordenada combina convexamente dois valores em $[-1, 1]$, $\mathbf{h}_t$ permanece limitado a $[-1, 1]$ sem precisar de uma $\tanh$ extra na saída (:numref:`fig_gru_cell`), e uma camada GRU requer $6d^2$ pesos recorrentes/de entrada em comparação com os $8d^2$ de uma LSTM. (GRUs fundidas de biblioteca aplicam $\mathbf{r}_t$ *após* multiplicar por $\mathbf{W}_\textrm{hh}$, para que todos os produtos matriciais recorrentes possam ser agrupados em uma única chamada; veja os exercícios.)

<!--en:fc2f9dbe-->
![A célula da GRU. A porta de redefinição filtra o estado anterior dentro do candidato $\tilde{\mathbf{h}}_t$; a porta de atualização combina o estado antigo e o candidato.](../img/mdl-modernrnn-gru-cell.svg)

<!--en:7e09b2af-->
## Treinando Redes com Portas

<!--en:ed16f781-->
### Recuperação com Atraso

<!--en:3854aee8-->
As equações com portas *permitem* memórias que duram centenas de passos, mas a descida de gradiente de fato as encontra? Testamos a retenção diretamente em uma tarefa sintética de *recuperação com atraso*: uma sequência começa com um dentre 8 símbolos-alvo (0–7), seguido por $T - 1$ tokens aleatórios de preenchimento sorteados dentre outros 8 símbolos (8–15), e no passo $T$ o modelo precisa classificar o símbolo inicial (acurácia de acaso $1/8 = 0.125$).

<!--en:670e68f9-->
Nosso modelo de avaliação (`RecallModel`) projeta tokens em embeddings de 32 dimensões, executa uma única camada recorrente de largura 64 e aplica um classificador linear no passo final. Ao longo de todo este capítulo, inicializamos todas as matrizes de pesos lineares, convolucionais e recorrentes com a inicialização normal de LeCun (variância $1 / n_\textrm{in}$) e vieses nulos (:numref:`sec_numerical_stability`).

<!--en:e19f0d4a-->
`init_lecun` aplica pesos normais de LeCun e vieses nulos em módulos lineares, convolucionais e recorrentes, e `Recurrent` encapsula módulos recorrentes do PyTorch para retornar apenas o tensor da sequência de saída.

<!--en:bd91aa99-->
Camadas lineares e projeções recorrentes de entrada do Flax já adotam por padrão a normal de LeCun, enquanto kernels recorrentes adotam matrizes ortogonais por padrão; passamos `recurrent_kernel_init` para usar a normal de LeCun também ali.

<!--en:e7e1a643-->
Comparamos seis configurações recorrentes organizadas em três pares:

<!--en:c7260d18-->
1. **RNNs simples:** uma com pesos recorrentes normais de LeCun ($\sigma = 1/\sqrt{64} = 1/8$) e um controle com pesos uniformes em $[-1/8, 1/8]$ (variância igual a $1/3$ da normal de LeCun).

<!--en:529aca41-->
2. **LSTM e GRU padrão:** vieses das portas nulos, de modo que todas as portas começam perto de $\sigma(0) = 1/2$ (meia-vida de 1 passo).

<!--en:517ea473-->
3. **LSTM e GRU com porta de retenção (`init_keep_gate`):** o viés da porta de esquecimento da LSTM e o viés da porta de atualização da GRU são inicializados em $+5$ ($\sigma(5) = 0.993$, meia-vida $\approx 100$ passos), e o viés da porta de entrada da LSTM é definido como $-5$ ($\sigma(-5) = 1 - \sigma(5) = 0.007$). Parear $b_\textrm{i} = -b_\textrm{f}$ limita a magnitude da célula da LSTM por $\sigma(-5)/(1 - \sigma(5)) = 1$ ao longo de extensos trechos de preenchimento, evitando que a $\tanh$ de saída sature e reproduzindo o acoplamento nativo $1 - \mathbf{z}_t$ da GRU (veja :citet:`Jozefowicz.Zaremba.Sutskever.2015` e a *inicialização crono* de :citet:`Tallec.Ollivier.2018`).

<!--en:244c051e-->
O controle uniforme corresponde à inicialização padrão de `nn.RNN` no PyTorch.

<!--en:4c82f655-->
Observe o que a aritmética elementar prevê para as redes com portas padrão de viés zero: quando toda porta começa em $1/2$, o caminho direto entre o passo $1$ e o passo $T$ é atenuado por $2^{-(T-1)}$ em ambas as direções — cerca de $10^{-6}$ em $T = 20$ (ainda distinguível em float32), mas $10^{-15}$ em $T = 50$. O estado no passo $T$ soma a contribuição do símbolo às contribuições de ordem $O(1)$ dos passos recentes, de modo que qualquer valor abaixo da precisão relativa de $\sim 10^{-7}$ do float32 é descartado por arredondamento antes que a leitura o veja, e o gradiente que retorna ao embedding do símbolo é igualmente pequeno. Esperamos, portanto, que a LSTM e a GRU padrão tenham êxito em $T = 20$ e falhem a partir de $T = 50$, ao passo que as variantes com porta de retenção devem ter êxito em todos os atrasos até $T = 200$.

<!--en:3b8b6a72-->
Salvamos as funções auxiliares de treinamento `train_queries`, `query_accuracy` e `train_delayed_recall` para reutilização em todas as tarefas sintéticas de recuperação deste capítulo.

<!--en:2690f6f9-->
Antes do treinamento, verifiquemos também o raio espectral e o maior valor singular das duas inicializações $64 \times 64$ da RNN simples:

<!--en:26989872-->
A matriz normal de LeCun possui raio espectral $1.02$ (exatamente na fronteira $\rho \approx 1$, em que os automodos dominantes nem desvanecem nem explodem quando os estados são pequenos), enquanto a matriz uniforme em escala padrão possui raio espectral $0.62$ (encolhendo os estados em $\sim 0.6$ por passo). Treinamos agora duas sementes de cada um dos seis modelos nos atrasos $T \in \{20, 50, 100, 200\}$.

<!--en:110da650-->
Os resultados confirmam a análise para a GRU e para todo atraso $T \ge 50$, e a corrigem para a LSTM:

<!--en:b5692cd5-->
- **LSTM e GRU padrão vs. com porta de retenção:** com vieses das portas nulos, a GRU acerta em $T = 20$ e ambas as células colapsam ao nível de acaso ($0.12$) em $T \ge 50$. A LSTM padrão, contudo, já é instável em $T = 20$, onde a aritmética previa sucesso. Aquela estimativa levou em conta apenas as portas de esquecimento. Não isolamos a causa, mas a mais provável é que o símbolo da LSTM precise também entrar na célula por uma porta de entrada semiaberta e sair dela por uma porta de saída semiaberta e uma $\tanh$, o que coloca $T = 20$ no limite do que o treinamento consegue recuperar. Com `init_keep_gate`, ambas alcançam acurácia de $1.00$ em todas as execuções e em todos os atrasos até $T = 200$.

<!--en:eb3c656b-->
- **RNN simples limítrofe vs. contrativa:** como a RNN normal de LeCun começa com raio espectral $\rho \approx 1$, algumas sementes carregam o símbolo surpreendentemente longe (até mesmo $T = 100$), embora sem confiabilidade entre sementes, enquanto a RNN de escala padrão com $\rho \approx 0.62$ oscila até $T = 50$ e falha em todas as sementes de $T = 100$ em diante. Portas com vieses bem inicializados convertem retenção espectral errática em controle de memória confiável por unidade.

<!--en:7c259aa7-->
### Redes com Portas em Texto

<!--en:2975b648-->
Na :numref:`subsec_gpt-rnn-baseline`, uma única RNN simples larga ficou atrás de um GPT de múltiplos blocos já após os primeiros bytes de contexto e nunca o alcançou. Para comparar misturadores de sequência em igualdade de condições, sem confundir recorrência com profundidade residual e MLPs por posição, inserimos todos os misturadores deste capítulo na mesma espinha dorsal residual pré-normalizada (`SeqLM`), seguindo a :numref:`sec_transformer-block`: embedding de tokens, uma pilha de blocos em que cada um aplica `H = H + mixer(norm(H))` seguido de um MLP GELU de duas camadas `H = H + mlp(H)`, além de uma normalização de camada final e cabeça linear de saída (:numref:`fig_seqlm_backbone`).

<!--en:5d939266-->
![A espinha dorsal compartilhada `SeqLM`. Um bloco soma ao fluxo residual a saída de um misturador e, em seguida, a de um MLP, cada qual após sua própria normalização de camada. Apenas o misturador muda de um modelo deste capítulo para o seguinte; os modelos de linguagem empilham $L = 4$ blocos.](../img/mdl-modernrnn-seqlm-backbone.svg)

<!--en:5155b5ae-->
Nosso baseline de atenção dentro de `SeqLM` é `AttentionMixer`, que encapsula atenção causal multicabeça com RoPE (:numref:`sec_gpt`, :numref:`sec_positional-information`), inicialização normal de LeCun e uma convolução causal separável em profundidade opcional sobre $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ (usada mais adiante na :numref:`sec_hybrids`).

<!--en:5b9d52b2-->
Salvamos também três funções auxiliares de avaliação usadas ao longo do capítulo. Primeiro, `loss_by_position` calcula a entropia cruzada média de validação em nats em cada posição da janela de contexto:

<!--en:cf6ffb78-->
Em seguida, `train_text` treina um modelo por 1000 passos do AdamW (aquecimento de 100 passos até $2 \times 10^{-3}$ seguido de decaimento em cosseno), e `text_table` executa duas sementes por configuração para reportar contagem de parâmetros, perdas de validação geral e por faixa de posição (`0-15`, `16-63`, `64-127`), além de milissegundos por passo:

<!--en:8d04044e-->
Avaliamos agora nossos misturadores recorrentes e de atenção no WikiText-103 em nível de bytes (`d2l.WikiText103`, janelas de 128 bytes, tamanho de lote 64):

<!--en:60d57e3b-->
Cada `text_model` empilha 4 blocos residuais com largura $d = 256$, comparando uma `RNN` simples, uma `LSTM`, uma `GRU` e `attention` causal de 8 cabeças, além de uma RNN simples pareada em parâmetros ampliada para $d = 302$ ($3.81\textrm{M}$ parâmetros, igualando a pilha GRU):

<!--en:c908f717-->
Chamar `text_table` treina duas execuções de cada variante e exibe a comparação lado a lado:

<!--en:a8188d4f-->
Três conclusões destacam-se na tabela:

<!--en:42e577bd-->
1. **Empilhamento residual + portas:** simplesmente colocar 4 camadas estreitas de RNN $\tanh$ dentro de uma espinha dorsal residual pré-normalizada + MLP já alcança $\sim 1.35$ nats/byte — empatando com o GPT SwiGLU de 6 blocos da :numref:`sec_gpt`. Substituir o misturador de RNN simples por uma LSTM ou GRU reduz a perda de validação em mais $0.05$ nats/byte (para $\sim 1.30$), enquanto alargar a RNN simples para igualar os parâmetros da GRU (`RNN, d=302`) fecha menos de um terço dessa diferença (cerca de $1.33$).

<!--en:888f5c11-->
2. **Aproveitamento de contexto curto:** em todos os modelos nesse regime de 1000 passos e 128 bytes, a perda cai acentuadamente da faixa `0-15` para `16-63` e muda menos de $0.005$ além do byte 16. Aqui as portas conquistam sua vantagem gerenciando com mais eficácia o contexto de bytes de curto alcance, e não carregando memórias de 100 passos; a pilha de atenção (cerca de $1.38$) já fica atrás dos misturadores recorrentes nos primeiros 16 bytes sob esse orçamento reduzido de treinamento.

<!--en:c62c5daf-->
3. **Custo por passo:** apesar dos laços fundidos de biblioteca, a LSTM e a GRU levam de $1.4\times$ a $3\times$ mais tempo por passo de treinamento do que a RNN simples. A causa é o trabalho dentro de cada passo: três ou quatro produtos de portas onde a RNN simples calcula apenas um. Não se trata da avaliação sequencial, pois a RNN simples aguarda o estado oculto $\mathbf{h}_{t-1}$ do passo anterior da mesma maneira. Em 128 passos essa dependência ainda não é o custo dominante, de modo que esta tabela não pode mostrá-lo. A varredura de comprimentos da :numref:`subsec_linear-recurrence-cost` o isola: lá o tempo por passo da GRU cresce mais de quinze vezes entre 512 e 16 384 tokens.

<!--en:30ac03ff-->
## Resumo

<!--en:293efa7e-->
Em uma rede recorrente simples, sinais e gradientes atravessam um produto de jacobianos de passo governado por uma única matriz compartilhada $\mathbf{W}_\textrm{hh}$, sobrevivendo por horizontes longos apenas quando seu raio espectral se situa perto de $1$. Redes recorrentes com portas introduzem um caminho aditivo de memória elemento a elemento $c_t = f_t c_{t-1} + i_t \tilde{c}_t$ controlado por portas sigmoides aprendidas. A LSTM separa uma célula de memória interna $\mathbf{c}_t$ (protegida por portas de entrada, esquecimento e saída) do estado exposto $\mathbf{h}_t$, enquanto a GRU acopla as portas de esquecimento e de entrada ($1 - \mathbf{z}_t$) e filtra o estado recorrente por meio de uma porta de redefinição $\mathbf{r}_t$ sobre um único vetor de estado. Na recuperação sintética com atraso, inicializar portas de esquecimento/atualização perto de $1$ (`init_keep_gate`) é decisivo, transformando acurácia de acaso em $T \ge 50$ em $100\%$ de recuperação em $T = 200$. No WikiText-103 em nível de bytes dentro de uma espinha dorsal residual (`SeqLM`), misturadores LSTM e GRU superam RNNs simples tanto de mesma largura quanto pareadas em parâmetros por $0.03$–$0.05$ nats/byte, mas sua dependência em relação a $\mathbf{h}_{t-1}$ dentro das portas ainda impõe $T$ passos sequenciais durante o treinamento.

<!--en:2294243a-->
## Exercícios

<!--en:ba88212b-->
1. **Mantendo um valor.** Suponha que o caractere no passo $s$ determine
   a predição em um passo muito posterior $t$, e que uma unidade LSTM deva
   transportá-lo de $s$ até $t$.
    1. Indique o valor que cada porta dessa unidade na :eqref:`lstm_gates`
       deve assumir no passo $s$, nos passos estritamente entre $s$ e $t$
       e no passo $t$. Em seguida, faça o mesmo para a porta de atualização de uma unidade GRU
       na :eqref:`gru_H`.
    1. Uma porta sigmoide nunca atinge 1. Suponha que a pré-ativação da porta de esquecimento
       permaneça igual a uma constante $b$, de modo que seu valor seja
       $\sigma(b)$ em todos os passos. Que fração do valor armazenado sobrevive a
       $k$ passos ao longo do caminho direto? Quão grande precisa ser $b$ para que 90% do
       valor sobrevivam a 1000 passos?
    1. Mostre que um viés na porta de esquecimento igual a $\log(T - 1)$ resulta em uma porta
       de esquecimento inicial de $1 - 1/T$ quando os pesos são zero, de modo que, para $T$
       grande, um valor armazenado decai por um fator de cerca de $e$ ao longo de $T$ passos.
       A *inicialização crono* de :citet:`Tallec.Ollivier.2018` sorteia
       o viés da porta de esquecimento de cada unidade como $\log u$, com $u$ uniforme em
       $[1, T_\textrm{max} - 1]$, e define $\mathbf{b}_\textrm{i} =
       -\mathbf{b}_\textrm{f}$. Mostre que, com pesos nulos, isso faz
       $\mathbf{f}_t + \mathbf{i}_t = 1$, e compare a atualização resultante da célula
       com a :eqref:`gru_H`.

<!--en:36eb5965-->
1. **Compressão na saída.** O nó de entrada $\tilde{\mathbf{c}}_t$ já é
   comprimido por uma $\tanh$, mas a :eqref:`lstm_update` aplica $\tanh$ a
   $\mathbf{c}_t$ novamente antes da porta de saída.
    1. Partindo de $\mathbf{c}_0 = \mathbf{0}$, mostre que cada elemento de
       $\mathbf{c}_t$ tem módulo menor que $t$. Mostre ainda que, se
       todo valor da porta de esquecimento for no máximo $f_\textrm{max} < 1$ e todo
       valor da porta de entrada for no máximo $i_\textrm{max}$, cada elemento permanece abaixo de
       $i_\textrm{max} / (1 - f_\textrm{max})$ em módulo, qualquer que seja $t$.
    1. Suponha que a saída fosse $\mathbf{h}_t = \mathbf{o}_t \odot
       \mathbf{c}_t$. Após muitos passos de acumulação, o que acontece com
       as pré-ativações das portas no passo seguinte, e que efeito isso tem sobre
       os gradientes que fluem pelas portas?

<!--en:cca46e2b-->
1. **Redefinição antes ou depois.** As camadas GRU fundidas dos frameworks de aprendizado
   profundo aplicam a porta de redefinição após o produto matricial recorrente. A menos
   da posição dos termos de viés, elas calculam o candidato
   $$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_\textrm{xh} \mathbf{x}_t + \mathbf{r}_t \odot (\mathbf{W}_\textrm{hh} \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h})$$
   no lugar da :eqref:`gru_tilde_H`.
    1. Mostre que os dois candidatos coincidem para todo $\mathbf{r}_t$ e
       $\mathbf{h}_{t-1}$ se e somente se $\mathbf{W}_\textrm{hh}$ for
       diagonal. Para uma $\mathbf{W}_\textrm{hh}$ geral, quais valores da porta de redefinição
       ainda os fazem coincidir?
    1. Os produtos de entrada $\mathbf{W}_{\textrm{x}\cdot} \mathbf{x}_t$ de todos os
       passos podem ser calculados como um único produto grande antes de a recorrência
       começar. Sob cada forma do candidato, quantos produtos matriciais
       envolvendo o estado anterior cada passo precisa realizar um após o
       outro? Por que kernels fundidos de GRU usam a forma acima?

<!--en:fc179a87-->
4. [code] **GRU do zero.** Escreva uma classe `GRUScratch` editando
   `LSTMScratch`: três cabeças seguindo a :eqref:`gru_gates` e a
   :eqref:`gru_tilde_H`, a atualização da :eqref:`gru_H` e um estado que
   consiste apenas em $\mathbf{h}_t$.
    1. Copie os pesos da camada GRU da biblioteca para sua camada, como fizemos
       para a LSTM, e compare as saídas. Elas não coincidirão. Use o
       exercício anterior para alterar uma linha de sua camada de modo que coincidam.
       (Mantenha também o último terço de `bias_hh_l0`, o viés recorrente
       do candidato, como um vetor separado dentro da porta de redefinição,
       ou zere-o antes de copiar.)
    1. Remova a porta de redefinição fixando $\mathbf{r}_t = \mathbf{1}$ e, em
       uma segunda camada, remova a porta de atualização fixando $\mathbf{z}_t =
       \mathbf{0}$. Antes de treinar, preveja a partir da :eqref:`gru_H` qual
       remoção prejudica mais a recuperação com atraso. Em seguida, execute o experimento da
       :numref:`subsec_delayed-recall` e verifique sua previsão.

<!--en:e6ee5b3c-->
4. [code] **GRU do zero.** Escreva uma classe `GRUScratch` editando
   `LSTMScratch`: três cabeças seguindo a :eqref:`gru_gates` e a
   :eqref:`gru_tilde_H`, a atualização da :eqref:`gru_H` e um estado que
   consiste apenas em $\mathbf{h}_t$.
    1. Copie os pesos da camada GRU da biblioteca para sua camada, como fizemos
       para a LSTM, e compare as saídas. Elas não coincidirão. Use o
       exercício anterior para alterar uma linha de sua camada de modo que coincidam.
    1. Remova a porta de redefinição fixando $\mathbf{r}_t = \mathbf{1}$ e, em
       uma segunda camada, remova a porta de atualização fixando $\mathbf{z}_t =
       \mathbf{0}$. Antes de treinar, preveja a partir da :eqref:`gru_H` qual
       remoção prejudica mais a recuperação com atraso. Em seguida, execute o experimento da
       :numref:`subsec_delayed-recall` e verifique sua previsão.

<!--en:f4fc336c-->
5. [code] **Os outros caminhos da célula.** ● Considere uma LSTM com uma entrada e
   uma unidade oculta, de modo que toda grandeza na :eqref:`lstm_gates` e na
   :eqref:`lstm_update` seja escalar, e denote por $w_\textrm{hf}$,
   $w_\textrm{hi}$ e $w_\textrm{hc}$ os pesos recorrentes da
   porta de esquecimento, da porta de entrada e do nó de entrada.
    1. A porta de saída $o_{t-1}$ depende de $h_{t-2}$, mas não de $c_{t-1}$.
       Usando $h_{t-1} = o_{t-1} \tanh(c_{t-1})$, deduza a derivada total
       $\textrm{d}c_t / \textrm{d}c_{t-1}$. Escreva-a como o valor do caminho direto
       $f_t$ mais uma correção, e fatore a correção em um termo do
       passo $t$ e na derivada $\textrm{d}h_{t-1} / \textrm{d}c_{t-1}$.
    1. Para quais valores das portas, de $\tilde{c}_t$ e de $c_{t-1}$
       a correção se anula? Quais dessas condições a rede consegue
       impor por meio de suas portas enquanto a célula armazena um valor?
    1. Treine uma LSTM na recuperação com atraso em um atraso no qual ela tenha sucesso. Para uma
       sequência de teste, calcule a norma do gradiente da perda em
       relação à célula $\mathbf{c}_{T-k}$ para todo $k$, por diferenciação
       automática, e compare-a com o gradiente transportado apenas pelo
       caminho direto, que multiplica elemento a elemento o gradiente em $\mathbf{c}_T$
       pelo produto dos valores da porta de esquecimento ao longo dos últimos
       $k$ passos. Onde as duas curvas se separam, e qual delas é maior?

<!--en:7e0201f4-->
1. [code] **Vazamento bidirecional.** ● Uma camada recorrente também pode ler a
   sequência de trás para frente. Uma rede *bidirecional*
   :cite:`Schuster.Paliwal.1997` executa uma segunda camada do último passo até
   o primeiro e concatena as saídas das duas, de modo que a
   representação de cada posição dependa da sequência inteira. Isso
   ajuda sempre que toda a entrada está disponível, como ao rotular as palavras de uma
   frase ou codificar uma frase para tradução. Um modelo de linguagem é
   outro caso.
    1. Construa um misturador bidirecional executando uma segunda LSTM sobre a
       sequência invertida, invertendo suas saídas, concatenando-as com
       as de uma LSTM direta e projetando o resultado de volta para a largura
       $d$. Treine `SeqLM` com esses misturadores no lugar das LSTMs da
       :numref:`subsec_deep-rnn`, usando `train_text`, e compare sua
       perda de validação com a do modelo direto. Explique o número obtido:
       qual entrada a camada reversa lê na posição $t$? O que
       o modelo poderia fazer no momento da geração, quando os bytes seguintes
       ainda não existem?
    1. Um preditor bidirecional sem vazamento para o byte $x_t$ combina o
       estado direto após o passo $t-1$ com o estado reverso após o passo
       $t+1$, modelando assim a probabilidade de $x_t$ dados todos os demais bytes
       da janela. Mostre, com uma sequência de dois tokens binários, que o
       produto dessas probabilidades condicionais sobre $t$ não precisa somar um sobre todas as
       sequências. O que isso implica para o uso desse produto na pontuação de
       sequências inteiras ou no cálculo de uma perplexidade?

<!--en:922f4127-->
[Discussões](https://d2l.discourse.group/t/1057)

<!--en:9ae4b930-->
[Discussões](https://d2l.discourse.group/t/18016)

<!--en:ebf0985c-->
Redes Recorrentes com Portas: LSTM e GRU<br>**desvanecimento de gradientes · portas sigmoides de decaimento · células de memória · inicialização do viés das portas · misturadores residuais de sequência**

<!--en:108647b1-->
::: {.slide title="Por Que RNNs Simples Perdem Contexto Gramatical de Longo Alcance"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:7103ba49-->
- **Sobrescrita completa do estado:** cada passo multiplica $\mathbf{h}_{t-1}$ por $\mathbf{W}_\textrm{hh}$ e o comprime via $\tanh$.

<!--en:3bb174bc-->
- **Decaimento geométrico do sinal:** em $w = 0.9$, perturbações encolhem para $0.9^{30} \approx 4\%$ ao longo de $30$ passos e $0.9^{100} \approx 0.003\%$ ao longo de $100$ passos.

<!--en:8520e448-->
::: {.slide title="Produtos de Jacobianos e a Fronteira do Raio Espectral"}

<!--en:3f6eb9b2-->
[Desvanecimento e Explosão de Gradientes]{.kicker}

<!--en:a4717ead-->
- **Regimes contrativos vs. expansivos:** como $|1 - h_s^2| \le 1$, as potências escalam como $\rho^k$ ($\rho = \max_i |\lambda_i(\mathbf{W}_\textrm{hh})|$) — desvanecendo quando $\rho < 1$ e explodindo quando $\rho > 1$.

<!--en:0a9d68d6-->
- **Assimetria da falha:** o corte de gradiente limita explosões, mas não consegue recuperar gradientes de longa defasagem perdidos por underflow.

<!--en:0cfd9f2e-->
::: {.slide title="De Somas Acumuladas Ilimitadas a Portas Aprendidas de Decaimento"}

<!--en:1eb1f3ff-->
[O Princípio das Portas]{.kicker}

<!--en:49379e14-->
- **Via expressa de gradiente elemento a elemento:** ao longo do trilho direto de memória, $\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s \le 1$ sem produto matricial por $\mathbf{W}_\textrm{hh}$.

<!--en:9ff7eb72-->
- **Horizonte ajustável:** manter $f_t \approx 0.99$–$0.999$ estende a meia-vida da memória de $1$ passo para $69$–$693$ passos.

<!--en:62e78e80-->
::: {.slide title="A Arquitetura de Memória de Longo e Curto Prazo (LSTM)"}

<!--en:3c66796d-->
[Mecânica da LSTM]{.kicker}

<!--en:fdb4f04c-->
A LSTM (Hochreiter & Schmidhuber, 1997; Gers et al., 2000) mantém uma **célula de memória** interna $\mathbf{c}_t \in \mathbb{R}^d$ e um **estado oculto** exposto $\mathbf{h}_t \in \mathbb{R}^d$:

<!--en:4af7bd2e-->
- **Três portas sigmoides em $(0, 1)^d$:** a porta de entrada $\mathbf{i}_t$, a porta de esquecimento $\mathbf{f}_t$ e a porta de saída $\mathbf{o}_t$ aplicam, cada uma, $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$.

<!--en:a58daf49-->
- **Nó de entrada candidato:** $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc}\mathbf{x}_t + \mathbf{W}_\textrm{hc}\mathbf{h}_{t-1} + \mathbf{b}_\textrm{c}) \in (-1, 1)^d$.

<!--en:05d8fa3b-->
- **Atualização aditiva da célula e leitura filtrada por porta:**
  $$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$
  com estado exposto $\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$.

<!--en:7633d7f4-->
::: {.slide title="Desacoplando o Armazenamento Interno da Saída Exposta"}

<!--en:e37170a7-->
[Retenção Silenciosa e Via Expressa de Gradiente]{.kicker}

<!--en:fded6141-->
- **Armazenamento silencioso até ser necessário:** manter $f_t = 0.95, i_t = 0.1$ preserva $c_t = 0.71$, enquanto uma porta de saída fechada ($o_t = 0.2$) protege as camadas seguintes ($h_t = 0.12$).

<!--en:50056636-->
- **Limitando a magnitude da célula:** comprimir via $\tanh(\mathbf{c}_t)$ na leitura mantém $\mathbf{h}_t \in (-1, 1)^d$ mesmo quando escritas repetidas empurram $|c_t| > 1$.

<!--en:fb0eeaa3-->
- **Jacobiano direto da célula:** ao longo do trilho superior da célula, $\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1} = \textrm{diag}(\mathbf{f}_t)$.

<!--en:ed1edc1f-->
::: {.slide title="Projeção Matricial Fundida de 4 Portas e Verificação" only="pytorch"}

<!--en:61aefc63-->
[Implementação da LSTM]{.kicker}

<!--en:f933c041-->
Como $\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ e $\mathbf{o}_t$ leem todos $(\mathbf{x}_t, \mathbf{h}_{t-1})$, empilhar seus pesos em $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ e $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$ calcula todas as quatro pré-ativações em um único produto matricial em lote por passo:

<!--en:adcf8cc0-->
Nosso laço implementado do zero coincide com `nn.LSTM` fundida até o erro de arredondamento em `float32` ($\sim 10^{-7}$), de modo que usamos kernels fundidos de biblioteca no treinamento.

<!--en:2ef06a9a-->
::: {.slide title="Projeção Matricial Fundida de 4 Portas e Verificação" only="jax"}

<!--en:61aefc63-2-->
[Implementação da LSTM]{.kicker}

<!--en:f933c041-2-->
Como $\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ e $\mathbf{o}_t$ leem todos $(\mathbf{x}_t, \mathbf{h}_{t-1})$, empilhar seus pesos em $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ e $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$ calcula todas as quatro pré-ativações em um único produto matricial em lote por passo:

<!--en:0b6a34a6-->
Nosso laço implementado do zero coincide com `nnx.LSTMCell` até o erro de arredondamento em `float32` ($\sim 10^{-7}$), de modo que usamos kernels fundidos de biblioteca no treinamento.

<!--en:7a6217cd-->
::: {.slide title="Unidades Recorrentes com Portas (GRU): Redefinição e Atualização Acopladas"}

<!--en:72ee2d92-->
[Arquitetura da GRU]{.kicker}

<!--en:9987a487-->
A GRU (Cho et al., 2014) funde a célula e o estado oculto em um único vetor $\mathbf{h}_t \in \mathbb{R}^d$ governado por duas portas:

<!--en:9a4bdf79-->
- **Porta de redefinição $\mathbf{r}_t$ e porta de atualização $\mathbf{z}_t$:** ambas calculadas via $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$.

<!--en:981a5fec-->
- **Candidato filtrado por redefinição:** $\mathbf{r}_t$ controla quanto do estado passado entra na proposta não linear:
  $$\tilde{\mathbf{h}}_t = \tanh\big(\mathbf{W}_\textrm{xh}\mathbf{x}_t + \mathbf{W}_\textrm{hh}(\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h}\big)$$

<!--en:0c562117-->
- **Interpolação convexa ($i_t = 1 - f_t$):**
  $$\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$$

<!--en:dbe0dff9-->
::: {.slide title="LSTM vs. GRU: Contrapartidas Estruturais e de Sistemas"}

<!--en:61810873-->
[Comparação Arquitetural]{.kicker}

<!--en:1c126ac6-->
- **Contagem de estados e portas:** a LSTM carrega dois vetores $(\mathbf{c}_t, \mathbf{h}_t)$ controlados por 3 portas independentes ($8d^2$ parâmetros); a GRU carrega um único vetor $\mathbf{h}_t$ com 2 portas ($6d^2$ parâmetros, $25\%$ menor).

<!--en:ebb04294-->
- **Mecanismo de limitação:** a LSTM limita $\mathbf{h}_t$ via leitura $\tanh(\mathbf{c}_t)$, enquanto a combinação convexa da GRU $\mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$ mantém $\mathbf{h}_t \in [-1, 1]^d$ automaticamente.

<!--en:cb528d8a-->
::: {.slide title="Teste Sintético de Estresse: O Benchmark de Recuperação com Atraso"}

<!--en:5e7332f1-->
[Configuração Experimental]{.kicker}

<!--en:2f678452-->
Equações com portas *representam* memórias longas, mas a descida de gradiente de fato as descobre? Testamos a retenção na **recuperação com atraso** sintética:

<!--en:56caead4-->
- **Estrutura da tarefa:** o passo $1$ apresenta um símbolo-alvo sorteado de $\{0, \ldots, 7\}$, seguido por $T - 1$ tokens aleatórios de preenchimento sorteados de $\{8, \ldots, 15\}$. No passo $T$, a rede precisa classificar o símbolo inicial (acurácia de acaso $= 1/8 = 0.125$).

<!--en:44e65bed-->
- **Arquitetura (`RecallModel`):** embedding de tokens ($d_\textrm{in} = 32$) $\to$ camada recorrente única ($d = 64$, pesos normais de LeCun) $\to$ classificador linear no passo $T$, treinada por $1{,}500$ passos do Adam ($\text{lr} = 3 \times 10^{-3}$, tamanho de lote $128$).

<!--en:e28e7fc3-->
::: {.slide title="Armadilha: Portas com Viés Zero Começam com Memória de 1 Passo"}

<!--en:4f4ec00e-->
[Risco de Inicialização]{.kicker}

<!--en:60de47a1-->
- **Meia-vida inicial de um passo:** com $\mathbf{b}_\textrm{f} = \mathbf{0}$, as portas começam em $\sigma(0) = 1/2$, atenuando o gradiente direto do passo $T$ até o passo $1$ por $2^{-(T-1)}$.

<!--en:44b8bb72-->
- **Barreira de underflow em $T \ge 50$:** enquanto $2^{-19} \approx 1.9 \times 10^{-6}$ em $T=20$ sobrevive em `float32`, $2^{-49} \approx 1.8 \times 10^{-15}$ em $T=50$ desaparece no arredondamento quando o estado o soma às contribuições de ordem $O(1)$ dos passos recentes.

<!--en:7b1b562c-->
::: {.slide title="Inicialização com Porta de Retenção e Limitação da Magnitude da Célula"}

<!--en:e33612ff-->
[Viés Crono e de Porta de Retenção]{.kicker}

<!--en:7c18aee3-->
- **Horizonte inicial de 100 passos:** definir $b_\textrm{f} = +5$ inicia as portas em $\sigma(5) \approx 0.9933$ ($\tau_{1/2} \approx 103$ passos), preservando $0.9933^{50} \approx 71\%$ do gradiente ao longo de $50$ passos.

<!--en:d27dfe23-->
- **Viés de entrada pareado ($b_\textrm{i} = -5$):** deixar $b_\textrm{i} = 0$ permite que as células da LSTM cresçam até $|c_t| \le 0.5 / 0.0067 \approx 75$; definir $b_\textrm{i} = -b_\textrm{f} = -5$ acopla $i_t = 1 - f_t$, garantindo $|c_t| \le 1$.

<!--en:a4fea71a-->
::: {.slide title="Inicialização da RNN Simples: Limítrofe vs. Contrativa"}

<!--en:fa72b027-->
[Análise do Raio Espectral]{.kicker}

<!--en:ea14933f-->
Antes do treinamento, comparamos também duas inicializações de uma matriz recorrente $\mathbf{W}_\textrm{hh}$ de $64 \times 64$ em uma RNN simples:

<!--en:2432fe21-->
- **Normal de LeCun ($\mathcal{N}(0, 1/64)$):** pela lei circular da teoria de matrizes aleatórias, os autovalores preenchem o disco unitário ($\rho \approx 1.02$) mesmo que o maior valor singular seja $\approx 2.0$. Estados pequenos ao longo dos automodos dominantes nem desvanecem nem explodem.

<!--en:445b54d6-->
- **Uniforme padrão ($\mathcal{U}[-1/8, 1/8]$):** possui $1/3$ da variância da normal de LeCun, resultando em raio espectral $\rho \approx 0.62$ e contraindo todo sinal por $\sim 0.6^k$.

<!--en:2ea6e4f5-->
::: {.slide title="Resultados da Recuperação com Atraso de 20 a 200 Passos de Tempo"}

<!--en:dfdf448d-->
[Resultados Empíricos]{.kicker}

<!--en:f3e35938-->
Acurácia em duas sementes aleatórias nos atrasos $T \in \{20, 50, 100, 200\}$ (acaso $= 0.125$):

<!--en:7646dc3b-->
Inicializar vieses de esquecimento/atualização em $+5$ (`keep gate`) converte falha completa ($0.12$) em $T \ge 50$ em acurácia de $1.00$ em todas as sementes e atrasos até $T = 200$.

<!--en:b248e9d2-->
::: {.slide title="Por Que a Inicialização das Portas Decide a Recuperação de Longo Alcance"}

<!--en:c77cc3d1-->
[Interpretando a Varredura de Recuperação]{.kicker}

<!--en:6fada77c-->
Comparar os três pares de modelos na tabela de recuperação com atraso isola a arquitetura da inicialização:

<!--en:f02ff73c-->
- **LSTM e GRU com viés zero:** a GRU resolve $T = 20$ ($1.00$) e a LSTM é instável ali ($0.2$–$1.00$); ambas colapsam ao acaso ($0.12$–$0.14$) em $T \in \{50, 100, 200\}$ porque uma contribuição de $2^{-49}$ desaparece no arredondamento em `float32`.

<!--en:8b469768-->
- **LSTM e GRU com porta de retenção:** mesma arquitetura e contagem de parâmetros, mas começar em $\sigma(5) = 0.993$ produz **$1.00$ de acurácia em todas as execuções** de $T = 20$ até $T = 200$.

<!--en:29f7f6f1-->
- **RNN simples limítrofe vs. contrativa:** a RNN de LeCun com $\rho \approx 1.02$ carrega esporadicamente o símbolo até $T = 100$ (com alta variância entre sementes), enquanto a RNN uniforme com $\rho \approx 0.62$ oscila até $T = 50$ e falha de $T = 100$ em diante.

<!--en:143507d0-->
As portas substituem o ajuste frágil dos autovalores da matriz inteira por **decaimento aprendido por unidade**, desde que os vieses iniciais mantenham aberto o horizonte de gradiente.

<!--en:671fc43b-->
::: {.slide title="Benchmarks Justos de Linguagem via uma Pilha Residual Compartilhada"}

<!--en:7a563f94-->
[A Espinha Dorsal SeqLM]{.kicker}

<!--en:16332701-->
- **Arquitetura controlada:** embedding de bytes $\to$ $4$ blocos residuais pré-normalizados ($d = 256$, MLP GELU de $4d$) $\to$ LayerNorm + cabeça de saída em janelas de 128 bytes do WikiText-103.

<!--en:c0c2dc4d-->
- **Isolando o misturador:** apenas `mixer(·)` muda ao longo das §§{sec_lstm}–§{num:sec_hybrids}.

<!--en:99503069-->
::: {.slide title="WikiText-103 em Nível de Bytes: Misturadores Comparados Lado a Lado"}

<!--en:a94e4287-->
[Benchmark de Modelagem de Linguagem]{.kicker}

<!--en:71a0f821-->
Duas execuções por configuração reportando parâmetros, perda geral de validação (nats/byte), perda por faixa de posição na janela (`0-15`, `16-63`, `64-127`) e tempo por passo de treinamento:

<!--en:376d2625-->
::: {.slide title="Dissecando os Resultados no WikiText-103 e a Latência por Passo"}

<!--en:8d68a0f4-->
[Qualidade vs. Custo por Passo]{.kicker}

<!--en:5b9a50d9-->
Três lições de sistemas e modelagem emergem do benchmark no WikiText-103:

<!--en:554bcf87-->
1. **A pilha residual fecha a defasagem da RNN simples:** simplesmente colocar $4$ camadas estreitas de RNN $\tanh$ dentro de `SeqLM` atinge $\sim 1.35$ nats/byte — igualando o GPT SwiGLU de 6 blocos do Capítulo §{num:chap_transformers} e superando a pilha `attention` GELU de 4 blocos ($1.38$) nesse orçamento de $1{,}000$ passos.

<!--en:2fbf567c-->
2. **Portas superam o simples aumento de parâmetros:** substituir a RNN simples por uma `LSTM` ou `GRU` reduz a perda em $0.05$ nats/byte, chegando a $\sim 1.30$, enquanto alargar a RNN simples para igualar os $3.81\text{M}$ parâmetros da GRU (`RNN, d=302`) fecha menos de um terço dessa diferença ($\sim 1.33$).

<!--en:f849879b-->
3. **Custo por passo:** `LSTM` e `GRU` levam **$1.4\times$–$3\times$ mais tempo por passo** do que a RNN simples porque cada passo calcula três ou quatro produtos de portas em vez de um. Todas as três aguardam $\mathbf{h}_{t-1}$; a varredura de comprimento da §{sec_linear-recurrence} isola esse custo.

<!--en:7f673778-->
::: {.slide title="Teste de Conceitos: Meias-Vidas das Portas e Limites de Saturação"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:38a668a3-->
Resolva as três questões de projeto a seguir:

<!--en:a945c0d7-->
1. Se uma porta de esquecimento de LSTM for mantida em $f_t = 0.99$, qual é a meia-vida de sua memória em passos, e que fração de um gradiente direto da célula sobrevive a $k = 100$ passos?

<!--en:34910dc4-->
2. Por que `init_keep_gate` define o viés da porta de entrada da LSTM como $b_\textrm{i} = -5$ ao lado de $b_\textrm{f} = +5$, enquanto a GRU precisa apenas de $b_\textrm{z} = +5$?

<!--en:0aa2aab7-->
3. Por que o corte de gradiente consegue estabilizar uma RNN com raio espectral $\rho = 1.3$, mas não consegue consertar uma LSTM de viés zero na recuperação com atraso de $100$ passos?

<!--en:557b98b6-->
**Respostas:**

<!--en:7b6e0fba-->
1. Meia-vida $\tau_{1/2} = \ln 2 / \ln(1/0.99) \approx \mathbf{69\text{ steps}}$; após $100$ passos, $0.99^{100} \approx \mathbf{36.6\%}$ do gradiente direto sobrevive.

<!--en:16a6fdb9-->
2. A GRU acopla automaticamente seu peso de entrada a $1 - z_t = 1 - \sigma(5) = \sigma(-5)$; em uma LSTM, deixar $b_\textrm{i} = 0$ ($i_t = 0.5$) permite que estados de célula cresçam até $0.5 / (1 - 0.9933) \approx 75$, saturando $\tanh(c_t)$.

<!--en:b02d74d4-->
3. O corte reescalona gradientes excessivamente grandes para baixo, ao passo que $2^{-99} \approx 1.6 \times 10^{-30}$ sofre underflow para zero em `float32` ao ser somado a gradientes recentes — destruindo a informação direcional.

<!--en:850eef61-->
::: {.slide title="Resumo: Arquiteturas Recorrentes Simples vs. com Portas"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:d9461fc0-->
| Arquitetura / configuração | Caminho direto de memória | Parâmetros recorrentes ($d_\textrm{in}=d$) | Acurácia de recuperação em $T=200$ | WikiText-103 (nats/byte) | Profundidade no treinamento |

<!--en:05f7c249-->
| **RNN simples (escala uniforme)** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$, $\rho \approx 0.62$ | $2d^2$ | $0.12$ (acaso) | — | $T$ passos sequenciais |

<!--en:448fd2e5-->
| **RNN simples (normal de LeCun)** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$, $\rho \approx 1.02$ | $2d^2$ | $0.12$–$0.24$ (até $1.00$ em $T=100$) | $1.346$–$1.349$ ($1.332$–$1.337$ em $d=302$) | $T$ passos sequenciais |

<!--en:9bf0431c-->
| **LSTM (viés zero nas portas)** | $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$, $f_0 = 0.5$ | $8d^2$ | $0.12$ (acaso em $T \ge 50$) | **$1.292$–$1.296$** | $T$ passos sequenciais |

<!--en:10618da9-->
| **GRU (viés zero nas portas)** | $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1-\mathbf{z}_t)\odot \tilde{\mathbf{h}}_t$ | $6d^2$ | $0.12$–$0.13$ (acaso em $T \ge 50$) | **$1.297$–$1.300$** | $T$ passos sequenciais |

<!--en:47cfde43-->
| **LSTM / GRU (porta de retenção $+5$)** | Porta inicial $\sigma(5) = 0.993$ ($\tau_{1/2} \approx 103$) | $8d^2$ / $6d^2$ | **$1.00$** (todas as sementes) | — | $T$ passos sequenciais |

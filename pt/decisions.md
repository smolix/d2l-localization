# Decisions log: Português (pt)

Binding like a verified glossary entry (TRANSLATING.md §7). The lexicon below has one line per English term and sense, `- english / variant (sense) → term — note`; a work file shows only the lines whose English occurs in its unit. `l10n apply` appends a section per unit after the lexicon; each chapter's editorial pass folds them in with `bin/l10n fold pt <lines>` (DESIGN.md §5).

## Lexicon

<!-- l10n:lexicon -->
- a priori / a posteriori → a priori / a posteriori — invariable, no accent, no italics
- array → o array (os arrays) — never arranjo
- at the cost of → ao custo de
- banded matrix → a matriz em banda
- bias (layer parameter or statistical) → o viés; unbiased → não viesado
- bias-variance trade-off → o compromisso entre viés e variância — standalone trade-off = a contrapartida
- blessing (figurative, prose) → a vantagem — never bênção
- bound (verb, limit range/support) → delimitar; upper / lower bound → o limite superior / o limite inferior
- built-in → embutido; integrado; nativo
- code (program text) → o código
- Concept Check → Teste de Conceitos
- ConvNeXt / ResNet / VGG / LeNet / AlexNet → a ConvNeXt / a ResNet / a VGG / a LeNet / a AlexNet — feminine (a rede)
- deep learning → o aprendizado profundo
- dense layer (fully connected) → a camada densa; a camada totalmente conectada
- derive (a formula) → deduzir (a dedução) — never derivar (= differentiate)
- draw (random sample from a distribution) → sortear (o sorteio)
- edge (in an image) → a borda — graph edge = a aresta; region boundary = a fronteira
- edge map → o mapa de bordas
- ELBO (evidence lower bound) → o ELBO (o limite inferior da evidência)
- entry (of a matrix, vector, or tensor) → o elemento — never entrada (= input)
- expectation → a esperança; expected value → o valor esperado
- exploration / exploitation → a exploração / a explotação
- Fashion-MNIST → o Fashion-MNIST (masculine)
- feature → a característica — never recurso
- fires (detector output) → ativa; dispara — never vale
- flatten → achatar
- forward pass / backward pass → a passagem direta / a passagem reversa — never passagem para trás
- framework → o framework (os frameworks)
- gradient descent / stochastic gradient descent → a descida de gradiente / a descida de gradiente estocástica (o SGD)
- hand-crafted / hand-designed → projetado manualmente; projetado à mão
- image (2D pixel array) → a imagem
- in terms of → em termos de; em função de
- input / output → a entrada / a saída; input–output pair → o par entrada–saída
- kernel (convolution, kernel methods, GPU) → o kernel — linear-map null space = o núcleo
- locality → a localidade
- machine learning → o aprendizado de máquina
- minibatch → o minilote
- MLP (multilayer perceptron) → o MLP (os MLPs) — masculine (o perceptron multicamadas)
- notebook (Jupyter) → o notebook
- ODE / SDE / PDE → a EDO / a EDE / a EDP
- on-policy / off-policy → on-policy / off-policy — keep in English
- optimizer → o otimizador (o SGD, o Adam, o AdamW, o RMSProp)
- overfitting / underfitting → o sobreajuste / o subajuste
- padding / stride / pooling → o preenchimento / o stride / o pooling
- parameter / hyperparameter → o parâmetro / o hiperparâmetro
- patch (image region, im2col) → o patch (os patches, a matriz de patches) — trecho ok in informal prose; never recorte (= crop) or fragmento
- piecewise-constant → constante por trechos; constante por partes
- plot (verb) → traçar; traçar o gráfico de; fazer o gráfico de — never plotar
- post-training → o pós-treinamento
- pretraining / fine-tuning → o pré-treinamento / o ajuste fino
- reshape → remodelar; mudar a forma de; redimensionar (tensor axes) — never reformatar; image downsample = reduzir a resolução
- ridge point (roofline model) → o ponto de crista
- score matching / flow matching → o score matching / o flow matching — keep compound in English; log-density gradient = a função escore / o escore
- shape (tensor) → a forma (as formas)
- softmax (standalone noun) → o softmax — feminine only with explicit feminine head noun (a função softmax, a atenção softmax, a política softmax)
- spikes (signal/detector) → apresenta picos
- stack (layers or data structure) → a pilha; empilhar
- standard deviation / standard error → o desvio padrão / o erro padrão — no hyphen
- standard normal distribution → a distribuição normal padrão
- strided convolution → a convolução com stride
- throughput → a vazão
- trade-off (standalone) → a contrapartida; trades X for Y → troca X por Y
- translation equivariance / invariance → a equivariância à translação / a invariância à translação
- up to sign → a menos do sinal
- vertical → vertical
- window / sub-window → a janela / a subjanela
<!-- l10n:lexicon-end -->

# Decisions log: Português (pt)

Binding like a verified glossary entry (TRANSLATING.md §7). The lexicon below has one line per English term and sense, `- english / variant (sense) → term — note`; a work file shows only the lines whose English occurs in its unit. `l10n apply` appends a section per unit after the lexicon; each chapter's editorial pass folds them in with `bin/l10n fold pt <lines>` (DESIGN.md §5).

## Lexicon

<!-- l10n:lexicon -->
- array → o array
- banded matrix → a matriz em banda
- bias (layer parameter or statistical) → o viés; unbiased → não viesado
- bias-variance trade-off → o compromisso entre viés e variância
- built-in → embutido
- code (program text) → o código
- deep learning → o aprendizado profundo
- dense layer (fully connected) → a camada densa; a camada totalmente conectada
- derive (a formula) → deduzir — derivar = differentiate
- edge (in an image) → a borda — graph edge = a aresta; border = a margem
- edge map → o mapa de bordas
- entry (of a matrix, vector, or tensor) → o elemento — never entrada (= input)
- expectation → a esperança; expected value → o valor esperado
- exploration / exploitation → a exploração / a explotação
- feature → a característica — never recurso
- flatten → achatar
- framework → o framework
- gradient descent / stochastic gradient descent → a descida de gradiente / a descida de gradiente estocástica (o SGD)
- image (2D pixel array) → a imagem
- input / output → a entrada / a saída
- kernel (convolution, kernel methods, GPU) → o kernel — linear-map null space = o núcleo
- locality → a localidade
- machine learning → o aprendizado de máquina
- minibatch → o minilote
- notebook (Jupyter) → o notebook
- ODE / SDE / PDE → a EDO / a EDE / a EDP
- optimizer → o otimizador (o SGD, o Adam, o AdamW)
- overfitting / underfitting → o sobreajuste / o subajuste
- padding / stride / pooling → o preenchimento / o stride / o pooling
- parameter / hyperparameter → o parâmetro / o hiperparâmetro
- patch (image region) → o patch (os patches) — recorte = crop
- plot (verb) → traçar o gráfico de
- post-training → o pós-treinamento
- pretraining / fine-tuning → o pré-treinamento / o ajuste fino
- reshape → mudar a forma de — redimensionar = resize
- shape (tensor) → a forma
- stack (layers or data structure) → a pilha; empilhar
- standard normal distribution → a distribuição normal padrão
- strided convolution → a convolução com stride
- trade-off → o compromisso
- translation equivariance / invariance → a equivariância à translação / a invariância à translação
- vertical → vertical
- window → a janela
<!-- l10n:lexicon-end -->

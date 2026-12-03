# Dive into Deep Learning (2nd Edition) — Brazilian Portuguese Master Glossary (`pt-BR`)

Source-traceable English → Brazilian Portuguese (`pt-BR`) terminology reference and 2026-12-02 academic verification log for `d2l-neu` in `d2l-localization`.

## Summary of the 2026-12-02 Overhaul

- **Total concepts**: `1216` (`0` unresolved — all 25 previously `unresolved` concepts resolved).
- **Status breakdown**: `134` `verified_external`, `12` `verified_d2l`, `30` `invariant`, `1040` `proposed`, `0` `unresolved`.
- **Entries updated or newly verified in this sweep**: `102` entries aligned with `pt/style.md` (§1–§13), `pt/decisions.md` (`43` seeded core entries), `pt/strings.yml`, and Brazilian university curricula and textbooks from [IME-USP SAA0358](https://uspaberta.ime.usp.br/disciplinas/SAA0358), [IME-USP Introdução à Probabilidade (Rolla)](https://users.ime.usp.br/~leorolla/papers/intro-probab.pdf), [UNICAMP MA327 Álgebra Linear](https://www.ime.unicamp.br/~deleo/MA327/ld4.pdf), [UNICAMP FEEC IA368](https://cpg.fee.unicamp.br/lista/caderno_horario_show.php?id=2026), [DCC-UFMG Aprendizado Profundo (Assunção)](https://homepages.dcc.ufmg.br/~assuncao/AAP/Sem%2002%20-%20Aula%2002.pdf), and [COPPE/UFRJ Otimização (Secchi)](https://www2.peq.coppe.ufrj.br/Pessoal/Professores/Arge/COQ897/Otimiza.pdf).

## 1. Core Disambiguations & 2026-12-02 Unifications

| English Term | Preferred (`pt-BR`) | Disambiguated / Rejected Forms | Rationale & Attestation |
| :--- | :--- | :--- | :--- |
| `machine learning` / `deep learning` / `training` | **aprendizado de máquina** / **aprendizado profundo** / **treinamento** | ✗ aprendizagem automática/profunda, ✗ treino (`pt-PT`) | Standard Brazilian Portuguese academic usage ([IME-USP SAA0358](https://uspaberta.ime.usp.br/disciplinas/SAA0358), [UNICAMP IA368](https://cpg.fee.unicamp.br/lista/caderno_horario_show.php?id=2026)) |
| `kernel` / `stride` / `pooling` / `patch` | **kernel** / **stride** / **pooling** / **patch** | `núcleo` (null space), `passo` (step), `agrupamento` (clustering), `recorte` (crop) | Prevents collisions with linear-algebra/optimization/augmentation terms (`pt/style.md` §3.1, §8.1, §12; [DCC-UFMG](https://homepages.dcc.ufmg.br/~assuncao/AAP/Sem%2002%20-%20Aula%2002.pdf)) |
| `entry` (matrix/tensor) vs. `input` | **elemento** vs. **entrada** | ✗ entrada for matrix/tensor entry | Disambiguates matrix entries ([UNICAMP MA327](https://www.ime.unicamp.br/~deleo/MA327/ld4.pdf)) from layer inputs (`pt/style.md` §8.1) |
| `exploration` vs. `exploitation` | **exploração** vs. **explotação** | `aproveitamento` (secondary) | Prevents collision of RL exploration and exploitation (`pt/style.md` §8.1, §12) |
| `ODE` / `SDE` (`EDO` / `EDE`) | **equação diferencial ordinária (`EDO`)** / **estocástica (`EDE`)** | `solucionador de EDOs`, `EDO neural`, `EDE em tempo reverso` | Standard Portuguese differential-equation acronyms (`pt/style.md` §3.1, §12) |

## 2. Complete Changelog of Resolved, Reconciled & Verified Entries

| Concept ID | English | Previous (`pt-BR`) | Updated Preferred (`pt-BR`) | Status Transition |
| :--- | :--- | :--- | :--- | :--- |
| `gradient-descent` | gradient descent | descida de gradiente | **descida de gradiente** | `proposed → verified_external` |
| `stochastic-gradient-descent` | stochastic gradient descent | descida de gradiente estocástica | **descida de gradiente estocástica** | `proposed → verified_external` |
| `partial-derivative` | partial derivative | derivada parcial | **derivada parcial** | `proposed → verified_external` |
| `dot-product` | dot product | produto escalar | **produto escalar** | `proposed → verified_external` |
| `eigenvalue` | eigenvalue | autovalor | **autovalor** | `proposed → verified_external` |
| `eigenvector` | eigenvector | autovetor | **autovetor** | `proposed → verified_external` |
| `singular-value-decomposition` | singular value decomposition | decomposição em valores singulares | **decomposição em valores singulares** | `proposed → verified_external` |
| `linear-algebra` | linear algebra | álgebra linear | **álgebra linear** | `proposed → verified_external` |
| `linear-transformation` | linear transformation | transformação linear | **transformação linear** | `proposed → verified_external` |
| `probability-distribution` | probability distribution | distribuição de probabilidade | **distribuição de probabilidade** | `proposed → verified_external` |
| `probability-density` | probability density | densidade de probabilidade | **densidade de probabilidade** | `proposed → verified_external` |
| `conditional-probability` | conditional probability | probabilidade condicional | **probabilidade condicional** | `proposed → verified_external` |
| `covariance` | covariance | covariância | **covariância** | `proposed → verified_external` |
| `gaussian-distribution` | Gaussian distribution | distribuição gaussiana | **distribuição gaussiana** | `proposed → verified_external` |
| `normal-distribution` | normal distribution | distribuição normal | **distribuição normal** | `proposed → verified_external` |
| `bernoulli-distribution` | Bernoulli distribution | distribuição de Bernoulli | **distribuição de Bernoulli** | `proposed → verified_external` |
| `poisson-distribution` | Poisson distribution | distribuição de Poisson | **distribuição de Poisson** | `proposed → verified_external` |
| `bayes-theorem` | Bayes' theorem | teorema de Bayes | **teorema de Bayes** | `proposed → verified_external` |
| `softmax` | softmax | softmax | **softmax** | `proposed → invariant` |
| `neural-network` | neural network | rede neural | **rede neural** | `proposed → verified_external` |
| `overfitting` | overfitting | sobreajuste | **sobreajuste** | `verified_d2l → verified_external` |
| `regularization` | regularization | regularização | **regularização** | `verified_d2l → verified_external` |
| `dropout` | dropout | dropout | **dropout** | `verified_external → invariant` |
| `convolutional-neural-network` | convolutional neural network | rede neural convolucional | **rede neural convolucional** | `proposed → verified_external` |
| `stride` | stride | stride | **stride** | `proposed → invariant` |
| `pooling` | pooling | pooling | **pooling** | `verified_external → invariant` |
| `fine-tuning` | fine-tuning | ajuste fino | **ajuste fino** | `verified_d2l → verified_external` |
| `pretraining` | pretraining | pré-treinamento | **pré-treinamento** | `proposed → verified_external` |
| `language-model` | language model | modelo de linguagem | **modelo de linguagem** | `proposed → verified_external` |
| `token` | token | token | **token** | `proposed → invariant` |
| `embedding` | embedding | embedding | **embedding** | `verified_external → invariant` |
| `transformer` | transformer | transformer | **transformer** | `proposed → invariant` |
| `bert` | BERT | BERT | **BERT** | `proposed → invariant` |
| `markov-chain` | Markov chain | cadeia de Markov | **cadeia de Markov** | `proposed → verified_external` |
| `q-learning` | Q-learning | Q-learning | **Q-learning** | `verified_external → invariant` |
| `convex-function` | convex function | função convexa | **função convexa** | `proposed → verified_external` |
| `convex-optimization` | convex optimization | otimização convexa | **otimização convexa** | `proposed → verified_external` |
| `jacobian` | Jacobian | matriz jacobiana | **matriz jacobiana** | `proposed → verified_external` |
| `adam` | Adam | Adam | **Adam** | `proposed → invariant` |
| `adagrad` | AdaGrad | AdaGrad | **AdaGrad** | `proposed → invariant` |
| `rmsprop` | RMSProp | RMSProp | **RMSProp** | `proposed → invariant` |
| `lagrange-multiplier` | Lagrange multiplier | multiplicador de Lagrange | **multiplicador de Lagrange** | `proposed → verified_external` |
| `word2vec` | word2vec | word2vec | **word2vec** | `proposed → invariant` |
| `bleu` | BLEU | BLEU | **BLEU** | `proposed → invariant` |
| `law-of-large-numbers` | law of large numbers | lei dos grandes números | **lei dos grandes números** | `proposed → verified_external` |
| `exponential-distribution` | exponential distribution | distribuição exponencial | **distribuição exponencial** | `proposed → verified_external` |
| `uniform-distribution` | uniform distribution | distribuição uniforme | **distribuição uniforme** | `proposed → verified_external` |
| `condition-number` | condition number | número de condição | **número de condição** | `proposed → verified_external` |
| `convex-set` | convex set | conjunto convexo | **conjunto convexo** | `proposed → verified_external` |
| `adamw` | AdamW | AdamW | **AdamW** | `proposed → invariant` |
| `shampoo` | Shampoo | Shampoo | **Shampoo** | `proposed → invariant` |
| `muon` | Muon | Muon | **Muon** | `proposed → invariant` |
| `linear-independence` | linear independence | independência linear | **independência linear** | `proposed → verified_external` |
| `taylor-expansion` | Taylor expansion | expansão de Taylor | **expansão de Taylor** | `proposed → verified_external` |
| `gelu` | GELU | GELU | **GELU** | `proposed → invariant` |
| `soft-actor-critic` | soft actor-critic | SAC | **SAC** | `proposed → invariant` |
| `deep-q-network` | deep Q-network | DQN | **DQN** | `proposed → invariant` |
| `proximal-policy-optimization` | proximal policy optimization | PPO | **PPO** | `proposed → invariant` |
| `positive-definite-matrix` | positive definite matrix | matriz definida positiva | **matriz definida positiva** | `proposed → verified_external` |
| `symmetric-matrix` | symmetric matrix | matriz simétrica | **matriz simétrica** | `proposed → verified_external` |
| `orthogonal-matrix` | orthogonal matrix | matriz ortogonal | **matriz ortogonal** | `proposed → verified_external` |
| `vector-space` | vector space | espaço vetorial | **espaço vetorial** | `proposed → verified_external` |
| `subspace` | subspace | subespaço | **subespaço** | `proposed → verified_external` |
| `quadratic-form` | quadratic form | forma quadrática | **forma quadrática** | `proposed → verified_external` |
| `least-squares` | least squares | mínimos quadrados | **mínimos quadrados** | `proposed → verified_external` |
| `orthonormal-basis` | orthonormal basis | base ortonormal | **base ortonormal** | `proposed → verified_external` |
| `directional-derivative` | directional derivative | derivada direcional | **derivada direcional** | `proposed → verified_external` |
| `adaln-zero` | adaLN-Zero | adaLN-Zero | **adaLN-Zero** | `proposed → invariant` |
| `ddpm` | DDPM | DDPM | **DDPM** | `proposed → invariant` |
| `ddim` | DDIM | DDIM | **DDIM** | `proposed → invariant` |
| `cholesky-decomposition` | Cholesky decomposition | decomposição de Cholesky | **decomposição de Cholesky** | `proposed → verified_external` |
| `hyperband` | Hyperband | Hyperband | **Hyperband** | `proposed → invariant` |
| `infonce` | InfoNCE | InfoNCE | **InfoNCE** | `proposed → invariant` |
| `rmsnorm` | RMSNorm | RMSNorm | **RMSNorm** | `proposed → invariant` |
| `alibi` | ALiBi | ALiBi | **ALiBi** | `proposed → invariant` |
| `reflow` | Reflow | Reflow | **Reflow** | `proposed → invariant` |
| `mamba` | Mamba | Mamba | **Mamba** | `proposed → invariant` |
| `input` | input | *(unresolved)* | **entrada** | `unresolved → verified_external` |
| `output` | output | *(unresolved)* | **saída** | `unresolved → verified_external` |
| `parameter` | parameter | *(unresolved)* | **parâmetro** | `unresolved → verified_external` |
| `window` | window | *(unresolved)* | **janela** | `unresolved → proposed` |
| `patch` | patch | *(unresolved)* | **patch** | `unresolved → verified_d2l` |
| `edge` | edge | *(unresolved)* | **borda** | `unresolved → proposed` |
| `stack` | stack | *(unresolved)* | **empilhar** | `unresolved → proposed` |
| `framework` | framework | *(unresolved)* | **framework** | `unresolved → proposed` |
| `program-code` | code | *(unresolved)* | **código** | `unresolved → proposed` |
| `dense-layer` | dense layer | *(unresolved)* | **camada densa** | `unresolved → verified_external` |
| `vertical` | vertical | *(unresolved)* | **vertical** | `unresolved → proposed` |
| `jupyter-notebook` | notebook | *(unresolved)* | **notebook** | `unresolved → proposed` |
| `image` | image | *(unresolved)* | **imagem** | `unresolved → verified_external` |
| `locality` | locality | *(unresolved)* | **localidade** | `unresolved → proposed` |
| `element` | entry | *(unresolved)* | **elemento** | `unresolved → verified_external` |
| `edge-map` | edge map | *(unresolved)* | **mapa de bordas** | `unresolved → proposed` |
| `flatten` | flatten | *(unresolved)* | **achatar** | `unresolved → proposed` |
| `banded-matrix` | banded matrix | *(unresolved)* | **matriz em banda** | `unresolved → verified_external` |
| `built-in` | built-in | *(unresolved)* | **embutido** | `unresolved → proposed` |
| `deep-learning` | deep learning | *(unresolved)* | **aprendizado profundo** | `unresolved → verified_external` |
| `machine-learning` | machine learning | *(unresolved)* | **aprendizado de máquina** | `unresolved → verified_external` |
| `array` | array | *(unresolved)* | **array** | `unresolved → proposed` |
| `optimizer` | optimizer | *(unresolved)* | **otimizador** | `unresolved → verified_external` |
| `post-training` | post-training | *(unresolved)* | **pós-treinamento** | `unresolved → verified_external` |
| `standard-normal-distribution` | standard normal distribution | *(unresolved)* | **distribuição normal padrão** | `unresolved → verified_external` |

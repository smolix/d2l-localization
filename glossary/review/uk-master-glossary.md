# Dive into Deep Learning (2nd Edition) — Ukrainian Master Glossary (`uk`)

Source-traceable English → Ukrainian (`uk`) terminology reference and 2026-12-02 academic verification log for `smolix/d2l-neu` in `d2l-localization`.

## Summary of the 2026-12-02 Overhaul

- **Total concepts**: `1216` (`0` unresolved — all 11 previously `unresolved` concepts resolved).
- **Status breakdown**: `122` `verified_external`, `20` `invariant`, `1074` `proposed`, `0` `unresolved`.
- **Entries updated or newly verified in this sweep**: `158` entries aligned with `uk/style.md`, `uk/decisions.md` (`4,989` folded lexicon entries), all `234` translated chapters in `uk/book/`, and Ukrainian university textbooks/monographs from [Лавренюк (2024), КНУ ім. Тараса Шевченка](https://mechmat.knu.ua/wp-content/uploads/2024/05/alhorytmy-mashynnoho-navchannia.-hlyboki-nejromerezhi-v-zadachakh-mekhaniky-sutsilnykh-seredovyshch.pdf), [Єрмоленко та ін. (2024), КНУ](http://atom.knu.ua/books/AI_in_HEP.pdf), [Федорін (2022), КПІ ім. Ігоря Сікорського](https://ela.kpi.ua/bitstream/123456789/50934/1/MethodsCompIntell.pdf) ([практикум](https://ela.kpi.ua/bitstream/123456789/50933/1/MethodsCompIntellPract.pdf)), [Наконечний і Зінько (2022), КНУ ФКНК](https://satr.csc.knu.ua/NakjnechnyZinko-2022.pdf), [Венгерський і Гутік (2022), ЛНУ ім. Івана Франка](https://new.mmf.lnu.edu.ua/wp-content/uploads/2017/11/Comp_Geom.pdf), and [Покровський, Савчук та ін. (2021), КПІ](https://ela.kpi.ua/bitstream/123456789/41905/1/TPMS_Pokrovskyi_Savchuk.pdf).

## 1. Core Disambiguations & 2026-12-02 Unifications

| English Term | Preferred (`uk`) | Context / Secondary Forms | Rationale & Attestation |
| :--- | :--- | :--- | :--- |
| `bias` (layer) / `intercept` / `statistical bias` | **зміщення** / **вільний член** / **зміщення оцінки** | `параметр зміщення (bias)`, `упередженість` (societal/inductive) | Attested in [Прикладна статистика](https://files.znu.edu.ua/files/Bibliobooks/Inshi59/0043311.pdf), [Лекція 15 Dense](https://learn.ztu.edu.ua/pluginfile.php/443992/mod_resource/content/1/%D0%9B%D0%95%D0%9A%D0%A6%D0%86%D0%AF_15_%D0%A1%D0%A8%D0%86_%D0%A8%D0%90%D0%A0_DENSE.pdf), and [Держстат З028](https://data.rada.gov.ua/rada/file/f504242n15.pdf) |
| `deep learning` / `machine learning` | **глибоке навчання** / **машинне навчання** | `глибинне навчання` (secondary) | Matches book title *Занурення в глибоке навчання* and [Лавренюк (2024), КНУ](https://mechmat.knu.ua/wp-content/uploads/2024/05/alhorytmy-mashynnoho-navchannia.-hlyboki-nejromerezhi-v-zadachakh-mekhaniky-sutsilnykh-seredovyshch.pdf) |
| `computational graph` | **граф обчислень** | `обчислювальний граф` | Unified with 64 occurrences across `uk/book/` and `uk/decisions.md` |
| `evidence lower bound (ELBO)` | **варіаційна нижня межа** | `нижня межа логарифма маргінальної правдоподібності`, `ELBO` | Unified across variational inference and diffusion chapters |
| `Gaussian path` / `noise schedule` | **гауссівська траєкторія розподілів** / **графік зашумлення** | ✗ гауссівський шлях / ✗ графік зміни рівня шуму | Unified across all diffusion & flow-matching chapters; feminine agreement enforced in prose |
| `probability simplex` | **симплекс імовірностей** | `імовірнісний симплекс` | Unified across classification and constrained optimization chapters |
| `effective sample size` | **ефективний обсяг вибірки** | `ефективний розмір вибірки` | Unified across Bayesian MCMC and PPO importance-sampling diagnostics |
| `selective state space model` | **селективна модель простору станів** | `селективна модель у просторі станів` | Unified across modern recurrent / Mamba chapters |
| `upsampling` (2D vision) | **збільшення просторової роздільної здатності** | `підвищення частоти дискретизації` (1D signals) | Separates spatial CNN/UNet upsampling from 1D audio/signal resampling |
| `book` (`uk/strings.yml` & prose) | **книжка** (`книжки`, `книжці`) | ✗ книга (in UI strings) | Unified UI strings in `uk/strings.yml` with `uk/style.md` rule |

## 2. Complete Changelog of Resolved, Reconciled & Verified Entries

| Concept ID | English | Previous (`uk`) | Updated Preferred (`uk`) | Status Transition |
| :--- | :--- | :--- | :--- | :--- |
| `linear-regression` | linear regression | лінійна регресія | **лінійна регресія** | `proposed → verified_external` |
| `bias` | bias | зміщення | **зміщення** | `verified_external (expanded alternatives)` |
| `loss-function` | loss function | функція втрат | **функція втрат** | `proposed → verified_external` |
| `objective-function` | objective function | цільова функція | **цільова функція** | `proposed → verified_external` |
| `epoch` | epoch | епоха | **епоха** | `proposed → verified_external` |
| `gradient-descent` | gradient descent | градієнтний спуск | **градієнтний спуск** | `proposed → verified_external` |
| `stochastic-gradient-descent` | stochastic gradient descent | стохастичний градієнтний спуск | **стохастичний градієнтний спуск** | `proposed → verified_external` |
| `learning-rate` | learning rate | швидкість навчання | **швидкість навчання** | `proposed → verified_external` |
| `partial-derivative` | partial derivative | частинна похідна | **частинна похідна** | `proposed → verified_external` |
| `backpropagation` | backpropagation | зворотне поширення похибки | **зворотне поширення похибки** | `proposed → verified_external` |
| `automatic-differentiation` | automatic differentiation | автоматичне диференціювання | **автоматичне диференціювання** | `proposed → verified_external` |
| `computational-graph` | computational graph | обчислювальний граф | **граф обчислень** | `proposed → proposed` |
| `matrix` | matrix | матриця | **матриця** | `proposed → verified_external` |
| `tensor` | tensor | тензор | **тензор** | `proposed → verified_external` |
| `dot-product` | dot product | скалярний добуток | **скалярний добуток** | `proposed → verified_external` |
| `matrix-multiplication` | matrix multiplication | множення матриць | **множення матриць** | `proposed → verified_external` |
| `eigenvalue` | eigenvalue | власне значення | **власне значення** | `proposed → verified_external` |
| `eigenvector` | eigenvector | власний вектор | **власний вектор** | `proposed → verified_external` |
| `singular-value-decomposition` | singular value decomposition | сингулярний розклад | **сингулярний розклад** | `proposed → verified_external` |
| `linear-algebra` | linear algebra | лінійна алгебра | **лінійна алгебра** | `proposed → verified_external` |
| `linear-transformation` | linear transformation | лінійне перетворення | **лінійне перетворення** | `proposed → verified_external` |
| `identity-matrix` | identity matrix | одинична матриця | **одинична матриця** | `proposed → verified_external` |
| `determinant` | determinant | визначник | **визначник** | `proposed → verified_external` |
| `random-variable` | random variable | випадкова величина | **випадкова величина** | `proposed → verified_external` |
| `probability-distribution` | probability distribution | розподіл імовірностей | **розподіл імовірностей** | `proposed → verified_external` |
| `probability-density` | probability density | густина ймовірності | **густина ймовірності** | `proposed → verified_external` |
| `conditional-probability` | conditional probability | умовна ймовірність | **умовна ймовірність** | `proposed → verified_external` |
| `joint-distribution` | joint distribution | спільний розподіл | **спільний розподіл** | `proposed → verified_external` |
| `marginal-distribution` | marginal distribution | маргінальний розподіл | **маргінальний розподіл** | `proposed → verified_external` |
| `standard-deviation` | standard deviation | стандартне відхилення | **стандартне відхилення** | `proposed → verified_external` |
| `covariance` | covariance | коваріація | **коваріація** | `proposed → verified_external` |
| `gaussian-distribution` | Gaussian distribution | гауссівський розподіл | **гауссівський розподіл** | `proposed → verified_external` |
| `normal-distribution` | normal distribution | нормальний розподіл | **нормальний розподіл** | `proposed → verified_external` |
| `bernoulli-distribution` | Bernoulli distribution | розподіл Бернуллі | **розподіл Бернуллі** | `proposed → verified_external` |
| `poisson-distribution` | Poisson distribution | розподіл Пуассона | **розподіл Пуассона** | `proposed → verified_external` |
| `bayes-theorem` | Bayes' theorem | теорема Баєса | **теорема Баєса** | `proposed → verified_external` |
| `likelihood` | likelihood | правдоподібність | **правдоподібність** | `proposed → verified_external` |
| `maximum-likelihood` | maximum likelihood | максимальна правдоподібність | **максимальна правдоподібність** | `proposed → verified_external` |
| `cross-entropy` | cross-entropy | перехресна ентропія | **перехресна ентропія** | `proposed → verified_external` |
| `logistic-regression` | logistic regression | логістична регресія | **логістична регресія** | `proposed → verified_external` |
| `confusion-matrix` | confusion matrix | матриця помилок | **матриця помилок** | `proposed → verified_external` |
| `neural-network` | neural network | нейронна мережа | **нейронна мережа** | `proposed → verified_external` |
| `hidden-layer` | hidden layer | прихований шар | **прихований шар** | `proposed → verified_external` |
| `activation-function` | activation function | функція активації | **функція активації** | `proposed → verified_external` |
| `multilayer-perceptron` | multilayer perceptron | багатошаровий перцептрон | **багатошаровий перцептрон** | `proposed → verified_external` |
| `overfitting` | overfitting | перенавчання | **перенавчання** | `proposed → verified_external` |
| `underfitting` | underfitting | недонавчання | **недонавчання** | `proposed → verified_external` |
| `regularization` | regularization | регуляризація | **регуляризація** | `proposed → verified_external` |
| `hyperparameter` | hyperparameter | гіперпараметр | **гіперпараметр** | `proposed → verified_external` |
| `batch-normalization` | batch normalization | пакетна нормалізація | **пакетна нормалізація** | `proposed → verified_external` |
| `layer-normalization` | layer normalization | пошарова нормалізація | **пошарова нормалізація** | `proposed → verified_external` |
| `convolution` | convolution | згортка | **згортка** | `proposed → verified_external` |
| `convolutional-neural-network` | convolutional neural network | згорткова нейронна мережа | **згорткова нейронна мережа** | `proposed → verified_external` |
| `max-pooling` | max pooling | агрегування за максимумом | **агрегування за максимумом** | `proposed → verified_external` |
| `average-pooling` | average pooling | агрегування за середнім | **агрегування за середнім** | `proposed → verified_external` |
| `recurrent-neural-network` | recurrent neural network | рекурентна нейронна мережа | **рекурентна нейронна мережа** | `proposed → verified_external` |
| `encoder` | encoder | кодувальник | **кодувальник** | `proposed → verified_external` |
| `decoder` | decoder | декодувальник | **декодувальник** | `proposed → verified_external` |
| `transformer` | transformer | трансформер | **трансформер** | `proposed → verified_external` |
| `bert` | BERT | BERT | **BERT** | `proposed → invariant` |
| `autoencoder` | autoencoder | автокодувальник | **автокодувальник** | `proposed → verified_external` |
| `noise-schedule` | noise schedule | графік зміни рівня шуму | **графік зашумлення** | `proposed → proposed` |
| `reinforcement-learning` | reinforcement learning | навчання з підкріпленням | **навчання з підкріпленням** | `proposed → verified_external` |
| `convex-function` | convex function | опукла функція | **опукла функція** | `proposed → verified_external` |
| `convex-optimization` | convex optimization | опукла оптимізація | **опукла оптимізація** | `proposed → verified_external` |
| `adam` | Adam | Adam | **Adam** | `proposed → invariant` |
| `adagrad` | AdaGrad | AdaGrad | **AdaGrad** | `proposed → invariant` |
| `rmsprop` | RMSProp | RMSProp | **RMSProp** | `proposed → invariant` |
| `word2vec` | word2vec | word2vec | **word2vec** | `proposed → invariant` |
| `bleu` | BLEU | BLEU | **BLEU** | `proposed → invariant` |
| `principal-component-analysis` | principal component analysis | метод головних компонент | **метод головних компонент** | `proposed → verified_external` |
| `confidence-interval` | confidence interval | довірчий інтервал | **довірчий інтервал** | `proposed → verified_external` |
| `hypothesis-testing` | hypothesis testing | перевірка гіпотез | **перевірка гіпотез** | `proposed → verified_external` |
| `central-limit-theorem` | central limit theorem | центральна гранична теорема | **центральна гранична теорема** | `proposed → verified_external` |
| `law-of-large-numbers` | law of large numbers | закон великих чисел | **закон великих чисел** | `proposed → verified_external` |
| `cumulative-distribution-function` | cumulative distribution function | функція розподілу | **функція розподілу** | `proposed → verified_external` |
| `conditional-distribution` | conditional distribution | умовний розподіл | **умовний розподіл** | `proposed → verified_external` |
| `log-likelihood` | log-likelihood | логарифм правдоподібності | **логарифм правдоподібності** | `proposed → verified_external` |
| `beta-distribution` | Beta distribution | бета-розподіл | **бета-розподіл** | `proposed → verified_external` |
| `exponential-distribution` | exponential distribution | експоненційний розподіл | **експоненційний розподіл** | `proposed → verified_external` |
| `uniform-distribution` | uniform distribution | рівномірний розподіл | **рівномірний розподіл** | `proposed → verified_external` |
| `null-hypothesis` | null hypothesis | нульова гіпотеза | **нульова гіпотеза** | `proposed → verified_external` |
| `evidence-lower-bound` | evidence lower bound | нижня межа логарифма маргінальної правдоподібності | **варіаційна нижня межа** | `proposed → proposed` |
| `condition-number` | condition number | число обумовленості | **число обумовленості** | `proposed → verified_external` |
| `convex-set` | convex set | опукла множина | **опукла множина** | `proposed → verified_external` |
| `weight-initialization` | weight initialization | ініціалізація ваг | **ініціалізація ваг** | `proposed → verified_external` |
| `supervised-learning` | supervised learning | навчання з учителем | **навчання з учителем** | `proposed → verified_external` |
| `unsupervised-learning` | unsupervised learning | навчання без учителя | **навчання без учителя** | `proposed → verified_external` |
| `autoregressive-generation` | autoregressive generation | авторегресійна генерація | **авторегресійне генерування** | `proposed → proposed` |
| `encoder-decoder` | encoder-decoder | кодувальник-декодувальник | **кодувальник-декодувальник** | `proposed → verified_external` |
| `skip-gram` | skip-gram | skip-gram | **skip-gram** | `proposed → invariant` |
| `convolutional-layer` | convolutional layer | згортковий шар | **згортковий шар** | `proposed → verified_external` |
| `data-augmentation` | data augmentation | аугментація даних | **аугментація даних** | `proposed → verified_external` |
| `markov-chain-monte-carlo` | Markov chain Monte Carlo | метод Монте-Карло з ланцюгами Маркова | **методи Монте-Карло з ланцюгами Маркова** | `proposed → proposed` |
| `adamw` | AdamW | AdamW | **AdamW** | `proposed → invariant` |
| `shampoo` | Shampoo | Shampoo | **Shampoo** | `proposed → invariant` |
| `muon` | Muon | Muon | **Muon** | `proposed → invariant` |
| `linear-independence` | linear independence | лінійна незалежність | **лінійна незалежність** | `proposed → verified_external` |
| `covariance-matrix` | covariance matrix | коваріаційна матриця | **коваріаційна матриця** | `proposed → verified_external` |
| `one-hot-encoding` | one-hot encoding | кодування одиничним вектором стандартного базису | **кодування одиничними векторами стандартного базису** | `proposed → proposed` |
| `effective-sample-size` | effective sample size | ефективний розмір вибірки | **ефективний обсяг вибірки** | `proposed → proposed` |
| `eager-execution` | eager execution | негайне виконання | **режим негайного виконання** | `proposed → proposed` |
| `gelu` | GELU | GELU | **GELU** | `proposed → invariant` |
| `selective-state-space-model` | selective state space model | селективна модель у просторі станів | **селективна модель простору станів** | `proposed → proposed` |
| `positive-definite-matrix` | positive definite matrix | додатно визначена матриця | **додатно визначена матриця** | `proposed → verified_external` |
| `symmetric-matrix` | symmetric matrix | симетрична матриця | **симетрична матриця** | `proposed → verified_external` |
| `diagonal-matrix` | diagonal matrix | діагональна матриця | **діагональна матриця** | `proposed → verified_external` |
| `orthogonal-matrix` | orthogonal matrix | ортогональна матриця | **ортогональна матриця** | `proposed → verified_external` |
| `vector-space` | vector space | векторний простір | **векторний простір** | `proposed → verified_external` |
| `subspace` | subspace | підпростір | **підпростір** | `proposed → verified_external` |
| `quadratic-form` | quadratic form | квадратична форма | **квадратична форма** | `proposed → verified_external` |
| `least-squares` | least squares | метод найменших квадратів | **метод найменших квадратів** | `proposed → verified_external` |
| `singular-matrix` | singular matrix | вироджена матриця | **вироджена матриця** | `proposed → verified_external` |
| `invertible-matrix` | invertible matrix | оборотна матриця | **оборотна матриця** | `proposed → verified_external` |
| `pseudoinverse` | pseudoinverse | псевдообернена матриця | **псевдообернена матриця** | `proposed → verified_external` |
| `orthonormal-basis` | orthonormal basis | ортонормований базис | **ортонормований базис** | `proposed → verified_external` |
| `singular-value` | singular value | сингулярне значення | **сингулярне значення** | `proposed → verified_external` |
| `orthogonal-projection` | orthogonal projection | ортогональна проєкція | **ортогональна проєкція** | `proposed → verified_external` |
| `euclidean-norm` | Euclidean norm | евклідова норма | **евклідова норма** | `proposed → verified_external` |
| `frobenius-norm` | Frobenius norm | норма Фробеніуса | **норма Фробеніуса** | `proposed → verified_external` |
| `affine-transformation` | affine transformation | афінне перетворення | **афінне перетворення** | `proposed → verified_external` |
| `probability-simplex` | probability simplex | імовірнісний симплекс | **симплекс імовірностей** | `proposed → proposed` |
| `sample-mean` | sample mean | вибіркове середнє | **вибіркове середнє** | `proposed → verified_external` |
| `sample-variance` | sample variance | вибіркова дисперсія | **вибіркова дисперсія** | `proposed → verified_external` |
| `unbiased-estimator` | unbiased estimator | незміщена оцінка | **незміщена оцінка** | `proposed → verified_external` |
| `consistent-estimator` | consistent estimator | консистентна оцінка | **консистентна оцінка** | `proposed → verified_external` |
| `maximum-likelihood-estimator` | maximum likelihood estimator | оцінка максимальної правдоподібності | **оцінка максимальної правдоподібності** | `proposed → verified_external` |
| `type-i-error` | type I error | помилка першого роду | **помилка першого роду** | `proposed → verified_external` |
| `type-ii-error` | type II error | помилка другого роду | **помилка другого роду** | `proposed → verified_external` |
| `gaussian-path` | Gaussian path | гауссівський шлях | **гауссівська траєкторія розподілів** | `proposed → proposed` |
| `adaln-zero` | adaLN-Zero | adaLN-Zero | **adaLN-Zero** | `proposed → invariant` |
| `hinge-loss` | hinge loss | кусково-лінійна функція втрат hinge | **функція втрат hinge** | `proposed → proposed` |
| `upsampling` | upsampling | підвищення частоти дискретизації | **збільшення просторової роздільної здатності** | `proposed → proposed` |
| `large-language-model` | large language model | велика мовна модель | **велика мовна модель** | `proposed → verified_external` |
| `ddpm` | DDPM | DDPM | **DDPM** | `proposed → invariant` |
| `ddim` | DDIM | DDIM | **DDIM** | `proposed → invariant` |
| `class-conditioning` | class conditioning | обумовлення класом | **урахування мітки класу** | `proposed → proposed` |
| `frechet-inception-distance` | Fréchet Inception Distance | відстань Фреше в просторі ознак Inception | **відстань Фреше за ознаками Inception** | `proposed → proposed` |
| `cholesky-decomposition` | Cholesky decomposition | розклад Холєцького | **розклад Холєцького** | `proposed → verified_external` |
| `fidelity` | fidelity | рівень точності оцінювання | **реалістичність зразків** | `proposed → proposed` |
| `hyperband` | Hyperband | Hyperband | **Hyperband** | `proposed → invariant` |
| `infonce` | InfoNCE | InfoNCE | **InfoNCE** | `proposed → invariant` |
| `rmsnorm` | RMSNorm | RMSNorm | **RMSNorm** | `proposed → invariant` |
| `alibi` | ALiBi | ALiBi | **ALiBi** | `proposed → invariant` |
| `weight-tying` | weight tying | зв’язування ваг | **спільні ваги** | `proposed → proposed` |
| `reflow` | Reflow | Reflow | **Reflow** | `proposed → invariant` |
| `mamba` | Mamba | Mamba | **Mamba** | `proposed → invariant` |
| `element` | entry | *(unresolved)* | **елемент** | `unresolved → verified_external` |
| `edge-map` | edge map | *(unresolved)* | **карта країв** | `unresolved → proposed` |
| `flatten` | flatten | *(unresolved)* | **розгортати** | `unresolved → proposed` |
| `banded-matrix` | banded matrix | *(unresolved)* | **стрічкова матриця** | `unresolved → verified_external` |
| `built-in` | built-in | *(unresolved)* | **вбудований** | `unresolved → proposed` |
| `deep-learning` | deep learning | *(unresolved)* | **глибоке навчання** | `unresolved → verified_external` |
| `machine-learning` | machine learning | *(unresolved)* | **машинне навчання** | `unresolved → verified_external` |
| `array` | array | *(unresolved)* | **масив** | `unresolved → verified_external` |
| `optimizer` | optimizer | *(unresolved)* | **оптимізатор** | `unresolved → verified_external` |
| `post-training` | post-training | *(unresolved)* | **післянавчання** | `unresolved → proposed` |
| `standard-normal-distribution` | standard normal distribution | *(unresolved)* | **стандартний нормальний розподіл** | `unresolved → verified_external` |

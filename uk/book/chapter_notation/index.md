<!--en:168ab129-->
# Позначення

<!--en:dbaf2a9a-->
Чіткі й послідовні позначення значно полегшують зіставлення математичних понять із програмним кодом у книжці, що охоплює лінійну алгебру (linear algebra), математичний аналіз (calculus), теорію ймовірностей, оптимізацію (optimization) та сучасні архітектури нейронних мереж. У всій книжці послідовно розрізняємо типи об’єктів за шрифтом. Малими курсивними літерами ($x$) позначаємо скаляри (scalars), малими напівжирними ($\mathbf{x}$) — вектори (vectors), великими напівжирними ($\mathbf{X}$) — матриці (matrices), великими літерами без засічок ($\mathsf{X}$) — тензори вищих порядків (higher-order tensors), каліграфічними літерами ($\mathcal{X}$) — множини (sets), а великими курсивними ($X$) — випадкові величини (random variables).

<!--en:3a7674bd-->
У наведених нижче довідкових списках англійського оригіналу неозначений артикль *«a»* указує на загальну домовленість щодо позначень. Наприклад, запис «$x$: a scalar» (скаляр) означає, що малі курсивні літери загалом позначають скаляри. Означений артикль *«the»* указує на символ із фіксованим значенням, як у записі «$\mathbb{R}$: the set of real numbers» (множина дійсних чисел).

<!--en:38fc2576-->
Оскільки кількість літер обмежена, деякі поширені літери мають кілька значень у різних галузях. У кожному разі значення символу однозначно визначаємо за формою запису й контекстом. Наприклад, сигмоїда (sigmoid) $\sigma(\cdot)$ має аргумент у дужках. У позначенні стандартного відхилення (standard deviation) $\sigma_X$ нижній індекс позначає випадкову величину. Позначення сингулярного значення (singular value) $\sigma_i(\mathbf{X})$ має порядковий індекс і матрицю як аргумент, а в позначенні графіка зміни рівня шуму (noise schedule) $\sigma_t$ дифузійної моделі (diffusion model) індексом є час $t$. Нижче окремо вказуємо, де можлива неоднозначність. Розділи, що вводять багато спеціальних термінів, також починаються з окремої таблиці позначень. Це, зокрема, розділи про оптимізацію (:numref:`tab_mdl-opt-notation`), теорію інформації (information theory, :numref:`tab_mdl-it-notation`), динаміку (:numref:`tab_mdl-dyn-notation`), навчання з підкріпленням (reinforcement learning, RL, :numref:`tab_rl_notation`), генеративні змагальні мережі (generative adversarial networks, GANs, :numref:`tab_gan_notation`) і дифузійні моделі (:numref:`tab_diffusion-notation`). У завершальних підрозділах зібрано основні позначення для кількох поглиблених тем.

<!--en:b543a219-->
## Числові об’єкти

<!--en:1553b069-->
* $x$: скаляр (scalar)

<!--en:6f7adca9-->
* $\mathbf{x}$: вектор (vector), за замовчуванням вектор-стовпець (column vector)

<!--en:9039f3bc-->
* $(x_1, \ldots, x_n)$: вектор-стовпець з елементами $x_1, \ldots, x_n$, записаний в один рядок. Рядки матриці в тексті записуємо так само, наприклад «рядки $(0, 1, 2)$ і $(3, 4, 5)$»

<!--en:c4155746-->
* $\mathbf{X}$: матриця (matrix)

<!--en:5382b6c0-->
* $\mathsf{X}$: тензор (tensor) із понад двома осями

<!--en:a6b889b3-->
* $\mathbf{I}$: одинична матриця (identity matrix), розмірність якої визначає контекст (квадратна матриця з $1$ на головній діагоналі та $0$ на всіх інших позиціях)

<!--en:8a2976ff-->
* $\mathbf{0}$, $\mathbf{1}$: вектори, що складаються відповідно з одних нулів та одних одиниць. Їхню розмірність визначає контекст

<!--en:e6f5ea3a-->
* $x_i$: $i^\textrm{th}$ елемент вектора $\mathbf{x}$

<!--en:fba12516-->
* $x_{ij}$, $[\mathbf{X}]_{i,j}$: елемент матриці $\mathbf{X}$ на перетині рядка $i$ і стовпця $j$

<!--en:fcd1b3c7-->
## Теорія множин

<!--en:66d52d87-->
* $\mathcal{X}$: множина (set)

<!--en:53f0b6d2-->
* $\mathbb{R}$: множина дійсних чисел

<!--en:0bb19b3c-->
* $\mathbb{R}^n$: множина дійсних векторів розмірності $n$

<!--en:a77cb2f0-->
* $\mathbb{R}^{a\times b}$: множина дійсних матриць із $a$ рядками та $b$ стовпцями

<!--en:2af64644-->
* $|\mathcal{X}|$: потужність (cardinality), тобто кількість елементів множини $\mathcal{X}$

<!--en:add2aa69-->
* $\mathcal{A}\cup\mathcal{B}$: об’єднання (union) множин $\mathcal{A}$ і $\mathcal{B}$

<!--en:288bba92-->
* $\mathcal{A}\cap\mathcal{B}$: перетин (intersection) множин $\mathcal{A}$ і $\mathcal{B}$

<!--en:b3f689c6-->
* $\mathcal{A}\setminus\mathcal{B}$: різниця множин (set difference), тобто множина всіх елементів $\mathcal{A}$, які не належать $\mathcal{B}$

<!--en:c7827ae0-->
## Функції й оператори

<!--en:fb5d3c14-->
* $f(\cdot)$: функція (function)

<!--en:e82af5d0-->
* $\log(\cdot)$: натуральний логарифм (natural logarithm) за основою $e$

<!--en:d1fa7655-->
* $\log_2(\cdot)$: логарифм за основою $2$

<!--en:102e2f62-->
* $\exp(\cdot)$: експоненціальна функція (exponential function)

<!--en:75fcc17d-->
* $\sigma(\cdot)$: логістична сигмоїда (logistic sigmoid function), $\sigma(x) = 1/(1 + e^{-x})$

<!--en:3108b61c-->
* $\mathrm{softmax}(\mathbf{o})$: вектор значень функції softmax з елементами $\exp(o_i) / \sum_j \exp(o_j)$

<!--en:5be09752-->
* $\mathbf{1}(\cdot)$: функція-індикатор (indicator function), що дорівнює $1$, якщо її логічний аргумент істинний, і $0$ в іншому разі. Наявність аргументу відрізняє її від вектора $\mathbf{1}$, що складається з одних одиниць

<!--en:734d3617-->
* $\operatorname{argmax}_x f(x)$, $\operatorname{argmin}_x f(x)$: значення $x$, за якого $f(x)$ набуває відповідно найбільшого або найменшого значення

<!--en:83e60b16-->
* $\sum$: підсумовування елементів

<!--en:06207a7e-->
* $\prod$: добуток елементів

<!--en:dcdf5e98-->
* $O(\cdot)$: асимптотична верхня межа (asymptotic upper bound) з точністю до сталого множника, наприклад, коли витрати обчислювальних ресурсів оцінюємо в $O(n^2)$ операцій

<!--en:6fe9b800-->
* $\propto$: пропорційність (одна частина дорівнює іншій, помноженій на сталий множник, що не залежить від розглядуваної змінної)

<!--en:1a4dc64e-->
* $\stackrel{\textrm{def}}{=}$: рівність за означенням символу в лівій частині

<!--en:24e95e8f-->
## Лінійна алгебра

<!--en:2b69e940-->
* $(\cdot)^\top$: транспонування (transpose) вектора або матриці

<!--en:8e257c98-->
* $\mathbf{X}^{-1}$: обернена матриця (inverse matrix) до квадратної матриці $\mathbf{X}$

<!--en:f758a663-->
* $\mathbf{X}^{+}$: псевдообернена матриця Мура — Пенроуза (Moore–Penrose pseudoinverse) для матриці $\mathbf{X}$

<!--en:8069dc7a-->
* $\langle \mathbf{x}, \mathbf{y} \rangle$: внутрішній (скалярний) добуток (inner product, dot product) векторів $\mathbf{x}$ і $\mathbf{y}$, який також записуємо як $\mathbf{x}^\top \mathbf{y}$

<!--en:cc0f7397-->
* $\odot$: добуток Адамара (Hadamard product), тобто поелементний добуток

<!--en:2e0e7e5c-->
* $[\cdot, \cdot]$: конкатенація (concatenation) векторів або матриць

<!--en:f5af0971-->
* $\|\cdot\|_p$: векторна норма (vector norm) $\ell_p$

<!--en:b1629f49-->
* $\|\cdot\|$: евклідова норма (Euclidean norm), тобто норма $\ell_2$

<!--en:b6102a93-->
* $\|\mathbf{X}\|_2$: спектральна (операторна) норма (spectral norm, operator norm) матриці $\mathbf{X}$, що дорівнює її найбільшому сингулярному значенню (singular value)

<!--en:59374292-->
* $\|\mathbf{X}\|_F$: норма Фробеніуса (Frobenius norm) матриці $\mathbf{X}$, що дорівнює нормі $\ell_2$ вектора її елементів

<!--en:c08cca10-->
* $\|\mathbf{X}\|_*$: ядерна норма (норма сліду, англ. nuclear norm або trace norm) матриці $\mathbf{X}$, що дорівнює сумі її сингулярних значень

<!--en:83a161a4-->
* $\operatorname{diag}(\mathbf{x})$: діагональна матриця (diagonal matrix), на головній діагоналі якої стоять елементи вектора $\mathbf{x}$

<!--en:67f2c341-->
* $\operatorname{rank}\mathbf{X}$, $\operatorname{tr}\mathbf{X}$, $\det\mathbf{X}$: відповідно ранг (rank), слід (trace) і визначник (determinant) матриці $\mathbf{X}$

<!--en:02170e28-->
* $\lambda_i$, $\lambda_{\max}(\mathbf{X})$: відповідно власне значення (eigenvalue) квадратної матриці й найбільше власне значення симетричної матриці (symmetric matrix) $\mathbf{X}$

<!--en:e198b385-->
* $\sigma_i(\mathbf{X})$: $i^\textrm{th}$ сингулярне значення матриці $\mathbf{X}$ у порядку спадання (його слід відрізняти від сигмоїди $\sigma(\cdot)$)

<!--en:26003fb6-->
* $\kappa(\mathbf{X})$: число обумовленості (condition number) матриці $\mathbf{X}$, що дорівнює відношенню її найбільшого сингулярного значення до найменшого ненульового

<!--en:6381befc-->
* $\rho(\mathbf{X})$: спектральний радіус (spectral radius) квадратної матриці $\mathbf{X}$, що дорівнює найбільшому модулю серед її власних значень (його слід відрізняти від коефіцієнта кореляції $\rho(X, Y)$, наведеного нижче)

<!--en:c322f183-->
* $\mathbf{X}\succeq 0$, $\mathbf{X}\succ 0$: симетрична матриця $\mathbf{X}$ є додатно напіввизначеною (positive semidefinite, $\mathbf{X}\succeq 0$) або додатно визначеною (positive definite, $\mathbf{X}\succ 0$)

<!--en:60cfb36d-->
## Математичний аналіз

<!--en:bdb91049-->
* $\frac{dy}{dx}$, $f'(x)$: відповідно похідна (derivative) $y$ за $x$ і похідна функції $f$ у точці $x$

<!--en:f952525c-->
* $\frac{\partial y}{\partial x}$: частинна похідна (partial derivative) $y$ за $x$

<!--en:dcee0dfb-->
* $\nabla_{\mathbf{x}} y$: градієнт (gradient) скаляра $y$ за вектором $\mathbf{x}$

<!--en:33e03308-->
* $\mathbf{J}$, $\frac{\partial \mathbf{f}}{\partial \mathbf{x}}$: матриця Якобі (Jacobian matrix) векторнозначної функції (vector-valued function) $\mathbf{f}$ за $\mathbf{x}$

<!--en:fb49d508-->
* $\nabla^2 f$: матриця Гессе (Hessian matrix) функції $f$, утворена з її частинних похідних другого порядку

<!--en:36e0899e-->
* $\nabla \cdot \mathbf{f}$, $\Delta f$: відповідно дивергенція (divergence) векторного поля (vector field) $\mathbf{f}$ і лапласіан (Laplacian) скалярної функції $f$

<!--en:8785498d-->
* $\int_a^b f(x) \,dx$: визначений інтеграл (definite integral) функції $f$ від $a$ до $b$ за змінною $x$

<!--en:7704e7ef-->
* $\int f(x) \,dx$: невизначений інтеграл (indefinite integral), тобто сім’я первісних (antiderivatives) функції $f$ за змінною $x$

<!--en:41832806-->
## Теорія ймовірностей і теорія інформації

<!--en:f4e1706c-->
* $X$: випадкова величина (random variable)

<!--en:ff5c8c1d-->
* $P$: розподіл імовірностей (probability distribution)

<!--en:7c064ec6-->
* $X \sim P$: випадкова величина $X$ має розподіл $P$

<!--en:23431f0e-->
* $P(X=x)$: ймовірність (probability) того, що випадкова величина $X$ набуває значення $x$

<!--en:3e1deb21-->
* $P(X \mid Y)$: умовний розподіл імовірностей (conditional probability distribution) випадкової величини $X$ за заданого значення $Y$

<!--en:e56da4d5-->
* $p(\cdot)$: густина ймовірності (probability density function, PDF) або функція ймовірностей (probability mass function, PMF) для розподілу $P$

<!--en:c24c492c-->
* $\mathbb{E}[X]$: математичне сподівання (expectation) випадкової величини $X$

<!--en:ea850fe5-->
* $\mathbb{E}_{x \sim P}[f(x)]$: математичне сподівання $f(x)$, коли $x$ вибираємо з розподілу $P$

<!--en:cf0c9ffa-->
* $X \perp Y$: випадкові величини $X$ і $Y$ статистично незалежні (statistically independent)

<!--en:a55dcb48-->
* $X \perp Y \mid Z$: випадкові величини $X$ і $Y$ умовно незалежні (conditionally independent) за заданого значення $Z$

<!--en:3fcde23b-->
* $\sigma$, $\sigma_X$: відповідно стандартне відхилення (standard deviation) у загальному випадку й стандартне відхилення випадкової величини $X$

<!--en:ffbcd637-->
* $\textrm{Var}(X)$: дисперсія (variance) випадкової величини $X$, що дорівнює $\sigma^2_X$

<!--en:b0dc3197-->
* $\textrm{Cov}(X, Y)$: коваріація (covariance) випадкових величин $X$ і $Y$

<!--en:c0c96095-->
* $\boldsymbol{\Sigma}$: коваріаційна матриця (covariance matrix)

<!--en:5956b357-->
* $\rho(X, Y)$: коефіцієнт кореляції Пірсона (Pearson correlation coefficient) між величинами $X$ і $Y$, що дорівнює $\frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$

<!--en:c7936b1c-->
* $\mathcal{N}(\mu, \sigma^2)$: одновимірний гауссівський (нормальний) розподіл (Gaussian distribution) із середнім (mean) $\mu$ і дисперсією $\sigma^2$. Запис $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ позначає його багатовимірну форму

<!--en:72798c23-->
* $H(X)$, $h(X)$: відповідно ентропія Шеннона (Shannon entropy) дискретної випадкової величини $X$ й диференціальна ентропія (differential entropy) неперервної випадкової величини $X$

<!--en:b99715fd-->
* $I(X; Y)$: взаємна інформація (mutual information) між випадковими величинами $X$ і $Y$

<!--en:0509fe36-->
* $D_{\textrm{KL}}(P\|Q)$: дивергенція Кульбака — Лейблера (Kullback–Leibler divergence, KL), або відносна ентропія (relative entropy), від розподілу $P$ до розподілу $Q$

<!--en:1927e1b8-->
## Дані, моделі й навчання

<!--en:a07a11bd-->
* $n$: кількість прикладів у наборі даних (dataset)

<!--en:03fa9b0e-->
* $d$: кількість вхідних ознак (input features), тобто розмірність прикладу

<!--en:16ce3abd-->
* $\mathbf{x}^{(i)}$, $y^{(i)}$: вектор ознак (feature vector) і цільова мітка (target label) для $i^\textrm{th}$ прикладу

<!--en:0107d01d-->
* $\mathcal{D}$: набір даних, наприклад $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$

<!--en:75138db0-->
* $\mathbf{X} \in \mathbb{R}^{n \times d}$: матриця плану (design matrix) або матриця мініпакета (minibatch matrix), по одному прикладу в кожному рядку

<!--en:7a656ac6-->
* $\mathcal{B}$: мініпакет (minibatch) із $|\mathcal{B}|$ прикладів

<!--en:c096f8d5-->
* $\hat{y}$: передбачення (prediction) цільового значення $y$, отримане від моделі

<!--en:63bf8d44-->
* $\mathbf{w}$, $b$: вектор ваг (weight vector) і скалярний параметр зміщення (bias) лінійної моделі (linear model)

<!--en:288190d2-->
* $\mathbf{W}^{(\ell)}$, $\mathbf{b}^{(\ell)}$: матриця ваг (weight matrix) і вектор зміщень шару $\ell$, наприклад $\mathbf{W}^{(1)}$ для матриці ваг першого шару

<!--en:18bbe889-->
* $\theta$, $\boldsymbol{\theta}$: параметри (parameters) моделі. Коли об’єднуємо їх в один вектор, позначаємо його напівжирною літерою $\boldsymbol{\theta}$

<!--en:e3d2f287-->
* $l$, $\ell$: функція втрат (loss function) для окремого прикладу

<!--en:c50e10e7-->
* $L$: емпіричні втрати (empirical loss), усереднені за набором даних або мініпакетом

<!--en:bcd6dd8e-->
* $\eta$: швидкість навчання (learning rate), тобто довжина кроку (step size) градієнтного оптимізатора (gradient-based optimizer)

<!--en:08a8c7c8-->
* $\lambda$: сила регуляризації (regularization strength) за згасання ваг (weight decay) зі штрафним членом на основі норми $\ell_2$ у вигляді $\frac{\lambda}{2}\|\mathbf{w}\|^2$

<!--en:77407414-->
* $t$, $T$: дискретний часовий крок (time step) або момент неперервного часу $t$ і загальна довжина $T$ послідовності (sequence)

<!--en:6bdec9b0-->
* $\mathbf{x}_t$, $\mathbf{h}_t$: вхід (input) і прихований стан (hidden state) на часовому кроці $t$

<!--en:8eac3302-->
## Увага й трансформери

<!--en:f1492a82-->
Ці позначення вводимо в розділі про механізм уваги (attention, :numref:`chap_attention`). Їх використовуємо в усьому розділі про трансформери (transformers, :numref:`chap_transformers`) і в розділах, що на нього спираються.

<!--en:e1817408-->
* $\mathbf{q}$, $\mathbf{k}_i$, $\mathbf{v}_i$: вектор запиту (query) та вектори ключа (key) і значення (value) елемента $i$ (:numref:`sec_queries-keys-values`)

<!--en:0dc2f7fe-->
* $a(\mathbf{q}, \mathbf{k})$: функція оцінювання в механізмі уваги (attention scoring function), наприклад $\mathbf{q}^\top \mathbf{k} / \sqrt{d}$ для масштабованої уваги на основі скалярного добутку (scaled dot-product attention)

<!--en:80c27aca-->
* $\alpha(\mathbf{q}, \mathbf{k}_i)$: вага уваги (attention weight) для ключа $i$, яку отримуємо, застосувавши функцію softmax до оцінок усіх ключів

<!--en:53bf7480-->
* $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$: матриці, утворені складанням у стек (stacking) відповідно $n$ запитів, $m$ ключів і $m$ значень, по одному вектору в рядку. За цими матрицями механізм масштабованої уваги на основі скалярного добутку обчислює $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$ (:numref:`sec_attention-scoring-functions`)

<!--en:f54ed6a4-->
* $d$, $d_v$: розмірність (ширина) запитів і ключів ($d$) та значень ($d_v$)

<!--en:3c50e9f1-->
* $H$, $d_h$: кількість голів уваги (attention heads) і розмірність однієї голови, $d_h = d/H$ (:numref:`sec_multihead-attention`)

<!--en:c58b3d4a-->
## Моделі простору станів

<!--en:a2a7e4cc-->
Ці позначення вводимо в розділі про сучасні рекурентні нейронні мережі (:numref:`chap_modern_rnn`).

<!--en:5c0964d0-->
* $\mathbf{A}$, $\mathbf{B}$, $\mathbf{C}$, $D$: відповідно матриця переходу стану (state transition matrix), проєкція входу (input projection), оператор зчитування стану (output readout) і коефіцієнт прямої передачі (feedthrough) у моделі простору станів (state space model) (:numref:`subsec_state-space`). Останній коефіцієнт множить вхід у доданку прямої передачі (skip term)

<!--en:b0759425-->
* $N$: розмірність латентного стану (latent state) для кожного каналу (channel)

<!--en:403dc13d-->
* $\lambda_n$: $n^\textrm{th}$ елемент головної діагоналі діагональної матриці стану (параметр швидкості згасання). На кожному кроці згасання відповідної компоненти стану задає множник $e^{\Delta \lambda_n}$

<!--en:e3625723-->
* $\Delta$, $\Delta_t$: довжина кроку дискретизації (discretization) (:numref:`subsec_zoh`) і відповідна довжина кроку в архітектурі Mamba, де вона залежить від входу (input-dependent) і називається селективною (:numref:`sec_mamba`)

<!--en:c55e8f68-->
* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$: рекурентний стан (recurrent state) у формі матриці. Його оновлюємо за допомогою зовнішніх добутків (outer products) $\mathbf{v}_t \mathbf{k}_t^\top$, а зчитуємо за запитом $\mathbf{q}_t$ (:numref:`sec_matrix-state`). Розмірність ключа тут позначаємо $d_k$, а розмірність значення — $d_v$

<!--en:34b5c20e-->
* $\beta_t$: коефіцієнт запису (write strength), тобто швидкість навчання в дельта-правилі оновлення (delta update rule) (:numref:`sec_deltanet`)

<!--en:cbe6efec-->
## Навчання з підкріпленням

<!--en:c96e7fff-->
Ці позначення використовуємо в розділах про навчання з підкріпленням (reinforcement learning, RL, :numref:`chap_reinforcement_learning` і :numref:`chap_deep_rl`). :numref:`tab_rl_notation` містить повний перелік і вказує, у якому підрозділі означено кожне позначення.

<!--en:599d1165-->
* $\mathcal{S}$, $\mathcal{A}$: простір станів (state space) і простір дій (action space)

<!--en:001349d1-->
* $s_t$, $a_t$, $r_t$: стан, дія та скалярна винагорода (reward) на часовому кроці $t$

<!--en:44054002-->
* $P(s' \mid s, a)$: марковське ядро переходу (Markov transition kernel), що задає ймовірність переходу до стану $s'$ зі стану $s$ за дії $a$

<!--en:06cd841a-->
* $r(s, a)$: сподівана негайна винагорода (expected immediate reward) за виконання дії $a$ у стані $s$

<!--en:279ca80d-->
* $\gamma$: коефіцієнт дисконтування (discount factor), $\gamma \in [0, 1)$

<!--en:21544d8c-->
* $\tau$, $R(\tau)$: траєкторія (trajectory) $(s_0, a_0, r_0, s_1, \ldots)$ і її дисконтована накопичена винагорода (discounted return) $R(\tau) = \sum_t \gamma^t r_t$

<!--en:ac408b2c-->
* $\pi(a \mid s)$: стохастична стратегія (stochastic policy), що задає ймовірність вибору дії $a$ у стані $s$. Для детермінованої стратегії (deterministic policy) $\pi(s)$ позначає вибрану дію

<!--en:5f6b338a-->
* $\pi_\theta$, $J(\theta)$: стратегія з параметрами $\theta$ та її сподівана дисконтована накопичена винагорода

<!--en:2e31653a-->
* $V^\pi(s)$, $Q^\pi(s, a)$: функція цінності стану (state-value function) і функція цінності дії (action-value function) за стратегії $\pi$. Вони задають сподівану накопичену винагороду відповідно зі стану $s$ та зі стану $s$ за умови, що першою виконано дію $a$

<!--en:a7e33bab-->
* $V^*$, $Q^*$: оптимальні функції цінності стану й цінності дії

<!--en:32e96a75-->
* $A^\pi(s, a)$: функція переваги (advantage function), $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$

<!--en:dc80fa03-->
* $\delta_t$: похибка часової різниці (temporal-difference error, TD error) на кроці $t$

<!--en:c3a2bb6c-->
* $\epsilon$: ймовірність дослідження середовища (exploration) за $\epsilon$-жадібного вибору дій (epsilon-greedy action selection)

<!--en:f351aaeb-->
## Генеративні змагальні мережі

<!--en:f1166b6a-->
Ці позначення використовуємо в розділі про генеративні змагальні мережі (generative adversarial networks, GANs, :numref:`chap_gans`). :numref:`tab_gan_notation` містить повний перелік і вказує для кожного позначення підрозділ, де його означено, та поширені в літературі варіанти запису.

<!--en:4bbfd87f-->
* $p$, $q$, $m$: істинна густина розподілу даних (data distribution), густина розподілу, який моделює генератор (generator), і їхня суміш із рівними вагами $m = \tfrac12(p + q)$

<!--en:823ac510-->
* $x \sim p$, $x' \sim q$: окремий реальний зразок (sample) із розподілу даних і синтетичний зразок, отриманий від генератора

<!--en:4d71ce16-->
* $y$: двійкова мітка походження зразка ($y = 1$ для реальних даних і $y = 0$ для згенерованих зразків)

<!--en:e87417c0-->
* $z$, $G$: латентна змінна шуму (latent noise variable) і мережа-генератор, яка породжує зразок $x' = G(z)$

<!--en:36103bee-->
* $D$: функція критика змагальної моделі (critic) або дискримінатора (discriminator), яка повертає логіт належності до класу реальних зразків (realness logit). Тоді $\sigma(D(x))$ — оцінка ймовірності того, що зразок $x$ реальний

<!--en:08d42f7f-->
* $V$: функція виграшу (value function) у мінімаксній грі з логарифмічними втратами (minimax log-loss game)

<!--en:e8ec8891-->
* $\rho = p/q$, $\lambda = \log \rho$: відношення правдоподібностей (likelihood ratio), тобто відношення густин (density ratio), і логарифм відношення густин (log-density ratio)

<!--en:20f2df45-->
* $\eta = p/(p + q)$: оптимальна за Баєсом апостеріорна ймовірність (posterior probability) належності до класу реальних зразків. У розділі про генеративні змагальні мережі (:numref:`chap_gans`) довжину кроку оптимізатора позначаємо $h$ замість $\eta$

<!--en:180c1813-->
* $f$, $D_f$: функція дивергенції (divergence function) і відповідна $f$-дивергенція (f-divergence)

<!--en:2d61659e-->
* $\Phi$, $d_{\mathrm{Rp}}$: цільова функція на парах (pairing objective), або релятивістська цільова функція (relativistic objective), та її значення за оптимального критика змагальної моделі

<!--en:f0ad3ecb-->
* $\gamma$, $R_1$, $R_2$: вага штрафу за градієнт (gradient penalty) і штрафи за градієнт із центром у нулі (zero-centered gradient penalties), які обчислюємо на реальних даних ($R_1$) і згенерованих зразках ($R_2$)

<!--en:29b79ea9-->
* $c$: змінна, що задає умову (conditioning variable), наприклад мітка класу (class label) або текстовий запит до моделі (text prompt)

<!--en:f23c6307-->
## Дифузійні моделі

<!--en:03ec2647-->
Ці позначення з розділу про дифузійні моделі (diffusion models, :numref:`chap_diffusion`) узгоджені з позначеннями в розділі про динаміку (:numref:`chap_mdl-dynamics`, :numref:`tab_mdl-dyn-notation`). У всій книжці дотримуємося єдиної домовленості щодо напряму часу. Незашумлені дані відповідають $t = 0$, чистий шум — $t = 1$, а алгоритми генерації зразків (generative samplers) інтегрують у зворотному напрямі від $t = 1$ до $t = 0$. У деяких працях про узгодження потоків (flow matching) прийнято протилежний напрям (:numref:`sec_diffusion-gaussian-paths`). :numref:`tab_diffusion-notation` містить позначення цього розділу та відповідні варіанти запису з наукових праць.

<!--en:4467f835-->
* $\mathbf{x}_0$, $\boldsymbol{\epsilon}$: незашумлена точка даних і незалежний від неї вектор стандартного гауссівського шуму (Gaussian noise), $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$

<!--en:e2a8f576-->
* $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$: зашумлений стан у момент $t \in [0, 1]$ на гауссівському шляху (Gaussian probability path)

<!--en:cafaa6cb-->
* $\alpha_t$, $\sigma_t$: коефіцієнти графіків зміни рівня сигналу й рівня шуму вздовж шляху. Ці позначення слід відрізняти від позначень швидкості навчання та стандартного відхилення даних

<!--en:65ffe1b2-->
* $\bar\alpha_t = \alpha_t^2$, $\beta(t)$: квадрат коефіцієнта сигналу для шляху зі збереженням дисперсії (variance-preserving path) та інтенсивність зашумлення (noising rate) на цьому шляху (:numref:`sec_diffusion-gaussian-paths`)

<!--en:fe3627af-->
* $k$, $T$, $\beta_k$: крок ланцюга дифузійної ймовірнісної моделі з усуненням шуму (denoising diffusion probabilistic model, DDPM), кількість кроків і дисперсія, яку додаємо на кроці $k$ (:numref:`sec_diffusion-gaussian-paths`)

<!--en:1806198a-->
* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$: логарифм відношення сигнал/шум (log-SNR), що монотонно спадає від $+\infty$ для незашумлених даних ($t=0$) до $-\infty$ для чистого шуму ($t=1$)

<!--en:83b101f7-->
* $p_t$, $\nabla \log p_t$: маргінальна густина (marginal density) розподілу $\mathbf{x}_t$ у момент $t$ і градієнт логарифма цієї густини (score function)

<!--en:871a4b2a-->
* $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol{\epsilon}}$: апостеріорні математичні сподівання (posterior expectations) $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ та $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, які передбачає мережа усунення шуму (denoising network)

<!--en:3d2c85b6-->
* $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol{\theta}}$, $\hat{\mathbf{u}}$: поле швидкості потоку імовірності (probability-flow velocity field), що переносить зразки вздовж шляху, нейронна мережа з параметрами $\boldsymbol{\theta}$, навчена наближати це поле, і швидкість, яку передбачає ця мережа

<!--en:1a3753de-->
* $\bar{\mathbf{x}} = \mathbf{x}_t / \alpha_t$, $\bar\sigma = \sigma_t / \alpha_t$: координати, у яких кожен гауссівський шлях має вигляд $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma \boldsymbol{\epsilon}$ і в яких алгоритми генерації зразків виконують кроки (:numref:`sec_diffusion-integration`). Тут риска над символом означає ділення на $\alpha_t$, тоді як у записі $\bar\alpha_t = \alpha_t^2$ вона означає піднесення до квадрата

<!--en:90803d42-->
* $\mathbf{v} = \alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0$: цільовий вектор у схемі передбачення $\mathbf{v}$ (v-prediction) (:numref:`sec_diffusion-gaussian-paths`)

<!--en:ee4944bd-->
* $\tilde{\mathbf{u}}$: поле швидкості з керуванням без класифікатора (classifier-free guidance) (:numref:`subsec_diffusion-images-guided`)

<!--en:853446e5-->
* $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$, $\mathbf{u}_{\textrm{ref}}$: середня швидкість (average velocity) між моментами $t$ і $s$ та еталонна швидкість (reference velocity), яку використовуємо у функціях втрат для дистиляції з малою кількістю кроків (few-step distillation). Еталоном слугує або передбачення $\hat{\mathbf{u}}$ моделі-вчителя (teacher model), або умовна швидкість (conditional velocity) $\boldsymbol{\epsilon} - \mathbf{x}_0$ (:numref:`sec_diffusion-few-step`)

<!--en:0c6982e3-->
* $c$, $\gamma$: сигнал, що задає умову (conditioning signal), і коефіцієнт керування (guidance scale) (:numref:`subsec_diffusion-images-guided`)

<!--en:75498650-->
[Обговорення](https://d2l.discourse.group/t/25)

<!--en:25a68c1e-->
# Динаміка — диференціальні рівняння й генеративні потоки

<!--en:5b5ca6dc-->
У кожному шарі залишкова мережа (residual network) додає до входу невеликий приріст, градієнтний спуск (gradient descent) крок за кроком змінює ваги в напрямі зменшення втрат, а дифузійна модель (diffusion model) перетворює шум на зображення за траєкторією, яку задає векторне поле (vector field), отримане під час навчання. У всіх трьох випадках застосовують дискретизацію (discretization) диференціальних рівнянь, які задають швидкість зміни стану. Звідси одразу виникають два практичні запитання. Якої найменшої кількості кроків достатньо алгоритму генерації зразків (sampler)? Як за самими прикладами зображень навчити модель визначати напрям поля швидкості або градієнта логарифма густини (score)?

<!--en:557aa4ba-->
Щоб відповісти на друге запитання, спершу пройдемо цей шлях у протилежному напрямі й поступово додамо шум до навчальних зображень. Хоча кожна частинка під дією шуму рухається непередбачувано, густина всієї хмари змінюється детерміновано. Якщо обернути цей процес, гауссівський шум (Gaussian noise) знову перетвориться на дані. Для цього потрібні засоби, яких попередні розділи ще не охоплювали. Зворотне поширення похибки (backpropagation) обчислює похідні для фіксованого графа обчислень, тоді як тут потрібно диференціювати розв’язок звичайного диференціального рівняння (ordinary differential equation, ODE). У попередньому викладі теорії ймовірностей ми не простежували, як густини змінюються з часом. Через броунівські прирости порядку $\sqrt{\Delta t}$ звичайне правило диференціювання складеної функції (chain rule) не діє.

<!--en:67dc6f1b-->
Розділ складається з трьох етапів. Спочатку простежимо еволюцію окремого стану за точними й чисельними розв’язками детермінованих ODE. Мода з найшвидшим згасанням задає верхню межу довжини кроку для градієнтного спуску й кожного явного методу Рунге — Кутти (:numref:`sec_mdl-euler-runge-kutta`), а пряміші траєкторії перенесення дають змогу генерувати зразки за кілька кроків (:numref:`sec_mdl-rectified-flow`). Принагідно з лінійних ODE з входом виведемо рекурентне співвідношення моделей простору станів (state space models, SSM) (:numref:`subsec_mdl-ode-driven-linear`, :numref:`sec_ssm`), а від глибоких залишкових мереж (:numref:`sec_resnet`) перейдемо до нейронних звичайних диференціальних рівнянь (neural ODEs) і неперервних нормалізувальних потоків (continuous normalizing flows) (:numref:`sec_mdl-neural-odes-cnf`). Далі узагальнимо правило диференціювання складеної функції за допомогою стохастичного аналізу (stochastic calculus) (:numref:`sec_mdl-sdes`) і простежимо зміну густини хмари за рівнянням Фоккера — Планка (Fokker–Planck equation). Побачимо, що для обернення часу (time reversal) досить знати *градієнт логарифма густини* $\nabla \log p_t$ (:numref:`sec_mdl-fokker-planck-probability-flow`). Нарешті, регресія за методом найменших квадратів (least-squares regression) на зашумлених або інтерпольованих парах дасть змогу навчити модель безпосередньо оцінювати цей градієнт або маргінальну швидкість (marginal velocity) без еталонних міток зі значеннями поля (:numref:`sec_mdl-score-matching-diffusion-flow`, :numref:`sec_mdl-flow-matching-transport`).

<!--en:518ab661-->
Якщо хочете відразу перейти до розділу про дифузійні моделі (:numref:`chap_diffusion`), під час першого читання можете пропустити неперервний метод спряжених рівнянь (continuous adjoint method) (:numref:`sec_mdl-adjoint-method`) й оптимальне транспортування (optimal transport) (:numref:`sec_mdl-ot-connection`). У більшості дослідів перевіряємо алгоритми генерації зразків на векторних полях, заданих у замкненій формі, щоб виокремити похибки дискретизації. Припускаємо, що ви знайомі з розкладами за власними значеннями (:numref:`sec_mdl-eigendecompositions`) і матрицями Якобі (:numref:`subsec_mdl-jacobian`) та вмієте знаходити умовні гауссівські розподіли (Gaussian conditioning). Теорія міри не потрібна.

<!--en:5f1d3268-->
## Позначення {.unnumbered}

<!--en:a2267486-->
:numref:`tab_mdl-dyn-notation` містить позначення, що повторюються в різних підрозділах. У кожному підрозділі нагадаємо потрібні позначення й означимо ті, які вживаємо лише в ньому. Якщо літера в таблиці має два значення, у відповідному рядку вказано, де вживаємо кожне з них.

<!--en:78248bb3-->
:Позначення в розділі про динаміку.

<!--en:969fc472-->
| Позначення | Значення | Де вперше вжито |

<!--en:812595bb-->
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | стан і його похідна за часом | :numref:`sec_mdl-odes-solvers` |

<!--en:b5c29849-->
| $\mathbf x_0$ | стан у момент $t=0$, тобто початок траєкторії, а в процесі зашумлення — точка даних | :numref:`sec_mdl-odes-solvers` |

<!--en:ad7aa4f0-->
| $\mathbf f(\mathbf x,t)$ | векторне поле ODE або дрейф стохастичного диференціального рівняння (stochastic differential equation, SDE) | :numref:`sec_mdl-odes-solvers`, :numref:`sec_mdl-sdes` |

<!--en:ffce713d-->
| $\Phi_t$ і $\Phi_{s\to t}$ | відображення потоку (flow map), $\Phi_t(\mathbf x_0)=\mathbf x(t)$, та відображення, що переводить стан у момент $s$ у стан у момент $t$ | :numref:`sec_mdl-odes-solvers` |

<!--en:5ba1410a-->
| $L$ | стала Ліпшиця для $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:eaf73320-->
| $T$ | кінцевий момент часу (горизонт) | :numref:`sec_mdl-odes-solvers` |

<!--en:1d00be30-->
| $\mathbf A$, $\lambda_j=a_j+\mathrm i\,b_j$, $\mathbf V$ і $\boldsymbol\Lambda$ | матриця лінійного поля $\dot{\mathbf x}=\mathbf A\mathbf x$, її власні значення, матриця власних векторів і діагональна матриця власних значень відповідно | :numref:`sec_mdl-odes-solvers` |

<!--en:4fe1fce3-->
| $\lambda$ | власне значення матриці $\mathbf A$ або матриці Якобі. В алгоритмах генерації зразків у зворотному часі це множник, що задає амплітуду доданого шуму $\lambda g$ | :numref:`sec_mdl-odes-solvers`, :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:6d5a6d1a-->
| $\mathbf K$ | матриця $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ повороту $\dot{\mathbf x}=\mathbf K\mathbf x$ | :numref:`sec_mdl-odes-solvers` |

<!--en:0435ba08-->
| $\mathbf J$ | матриця Якобі поля $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:010cff50-->
| $\mathbf x^\star$ | нерухома точка поля, $\mathbf f(\mathbf x^\star)=\mathbf 0$. Для градієнтного потоку (gradient flow) — критична точка функції втрат | :numref:`sec_mdl-odes-solvers` |

<!--en:f0264de4-->
| $\mathbf u(t)$, $\mathbf B$ | вхід і його матриця в рівнянні $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ | :numref:`sec_mdl-odes-solvers` |

<!--en:39bf118f-->
| $h$, $t_n=nh$, $\mathbf x_n$ | довжина кроку (позначаємо $\Delta t$ у підрозділах про SDE та потік імовірності, див. :numref:`sec_mdl-sdes` і :numref:`sec_mdl-fokker-planck-probability-flow`), часова сітка й стан у момент $t_n$ (точне значення або чисельне наближення) | :numref:`sec_mdl-odes-solvers`, :numref:`sec_mdl-euler-runge-kutta` |

<!--en:1ec22aa7-->
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | матриці точного кроку зі сталим входом упродовж інтервалу довжини $h$, $\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | :numref:`sec_mdl-odes-solvers` |

<!--en:13ffa0e2-->
| $R(z)$, $z=h\lambda$ | функція стійкості (stability function) чисельного методу та її аргумент | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:faee3d21-->
| $\varepsilon_n$ | глобальна похибка $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:abda2338-->
| $\mathcal L$, $\eta$, $\mathbf H$ | функція втрат, швидкість навчання, матриця Гессе | :numref:`sec_mdl-odes-solvers`, :numref:`sec_mdl-euler-runge-kutta` |

<!--en:303f859c-->
| $N$ | кількість кроків до кінцевого моменту часу. Кроки чисельного методу нумеруємо $n=1,\ldots,N$, де $Nh=T$ (у перших двох підрозділах кількість кроків також позначаємо $n$). У підрозділі про дифузійні моделі (:numref:`sec_mdl-score-matching-diffusion-flow`) це також кількість рівнів шуму $t=1,\ldots,N$ в імовірнісній моделі дифузії з усуненням шуму (denoising diffusion probabilistic model, DDPM) | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:cd91af6e-->
| $\boldsymbol\theta$ | параметри мережі | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:80068c08-->
| $\mathbf a(t)$ | спряжена змінна (adjoint state) | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:7240586f-->
| $p_t$ | густина розподілу стану в момент $t$ | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:4bc87d8f-->
| $\boldsymbol\epsilon$ | у підрозділі про неперервні нормалізувальні потоки (:numref:`sec_mdl-neural-odes-cnf`) — випадковий пробний вектор для оцінки сліду матриці. Починаючи з підрозділу про SDE (:numref:`sec_mdl-sdes`), позначає стандартний гауссівський шум, як у формулі $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$. У підрозділі про узгодження потоків (flow matching) (:numref:`sec_mdl-flow-matching-transport`) цей шум також позначаємо як $\mathbf x_1$, кінцеву точку траєкторії з боку шуму | :numref:`sec_mdl-neural-odes-cnf`, :numref:`sec_mdl-sdes` |

<!--en:5d65b758-->
| $\mathbf X_t$ ($X_t$ в одновимірному випадку) | стан стохастичного процесу в момент $t$, тобто випадкова величина. $\mathbf x$ — одне з її можливих значень | :numref:`sec_mdl-sdes` |

<!--en:67e1a8a6-->
| $\mathbf W_t$ | броунівський рух (Brownian motion) | :numref:`sec_mdl-sdes` |

<!--en:38783c60-->
| $g$, $g(t)$ і $\mathbf G$ | амплітуда шуму SDE (коефіцієнт дифузії), стала або змінна в часі, та матриця шуму | :numref:`sec_mdl-sdes` |

<!--en:7745aba9-->
| $\theta$ | швидкість згасання в процесі Орнштейна — Уленбека (Ornstein–Uhlenbeck process, OU) $dX=-\theta X\,dt+g\,dW$. У скалярному прикладі з підрозділу про нейронні ODE (:numref:`sec_mdl-neural-odes-cnf`) — параметр рівняння $\dot x=\theta x$ | :numref:`sec_mdl-neural-odes-cnf`, :numref:`sec_mdl-sdes` |

<!--en:b708859e-->
| $\alpha_t$, $\sigma_t$ | множник у виразі для середнього та стандартне відхилення величини $\mathbf X_t$ за заданого значення $\mathbf X_0$. Величина $\sigma_t$ задає рівень шуму | :numref:`sec_mdl-sdes` |

<!--en:9116a1ed-->
| $\phi$ | гладка функція стану в лемі Іто (Itô’s lemma) й пробна функція (test function) у виведенні рівняння Фоккера — Планка. В інших місцях позначає кут | :numref:`sec_mdl-sdes` |

<!--en:fcaf06cd-->
| $\psi$ | гладке скалярне поле в підготовчих відомостях із векторного аналізу | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d47a0041-->
| $\mathbf s_t=\nabla\log p_t$ і $\mathbf s_{\boldsymbol\theta}$ | градієнт логарифма густини та його оцінка, отримана внаслідок навчання | :numref:`sec_mdl-fokker-planck-probability-flow`, :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0d1ec1c3-->
| $\mathbf u_t$ і $\mathbf u_{\boldsymbol\theta}$ | швидкість перенесення густини $p_t$ (швидкість потоку ймовірності), яка не пов’язана із входом $\mathbf u(t)$, та її оцінка, отримана внаслідок навчання | :numref:`sec_mdl-fokker-planck-probability-flow`, :numref:`sec_mdl-flow-matching-transport` |

<!--en:89139d0b-->
| $\mathbf j$ | струм імовірності (probability current) | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:fff21276-->
| $\bar t=T-t$ | обернена шкала часу | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:2518d8d3-->
| $w_k$, $r_k(\mathbf x)$, $v_k$ | ваги компонент суміші, апостеріорні ймовірності належності до них та їхні дисперсії | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d7526930-->
| $\beta(t)$, $\beta_t$ і $\bar\alpha_t$ | інтенсивність у SDE зі збереженням дисперсії (variance-preserving SDE), коефіцієнт із графіка зашумлення (noise schedule) DDPM і накопичений добуток. Коефіцієнт приблизно дорівнює добутку $\beta(t)$ на довжину кроку, а в підрозділі про SDE його позначаємо $\beta_k$ (:numref:`sec_mdl-sdes`). Накопичений добуток $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$ дорівнює $\alpha_t^2$ | :numref:`sec_mdl-sdes`, :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:c6687a99-->
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | координати неявної моделі дифузії з усуненням шуму (denoising diffusion implicit model, DDIM), а саме точка після зміни масштабу $\mathbf x_t/\sqrt{\bar\alpha_t}$ і відповідне відношення амплітуди шуму до амплітуди сигналу $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0175a508-->
| $w(t)$ і $\gamma$ | вага рівня шуму $t$ у функції втрат і коефіцієнт керування (guidance scale) | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:32b140c1-->
| $\pi$ | спільний розподіл (coupling) пар «точка даних — зразок шуму», який також називають спарюванням (pairing) | :numref:`sec_mdl-flow-matching-transport` |

<!--en:cc94fe75-->
| $\mathrm i$, $\mathbf I$ | уявна одиниця (прямим шрифтом), одинична матриця | у всьому розділі |

<!--en:109c4cb5-->
Динаміка — диференціальні рівняння, стохастичні потоки й перенесення<br>**ODE і чисельні методи · нейронні ODE · SDE Іто · рівняння Фоккера — Планка в частинних похідних · узгодження градієнтів логарифмів густин · узгодження потоків**

<!--en:525812b2-->
::: {.slide title="Навіщо глибокому навчанню динаміка в неперервному часі"}

<!--en:e02fdbdc-->
[Мотивація]{.kicker}

<!--en:739b4546-->
- **Архітектури й оптимізатори як кроки Ейлера.** Блок ResNet $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}(\mathbf{x}_l)$ ($h=1$) і оновлення за градієнтним спуском $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla\mathcal{L}$ ($h=\eta$) — це кроки явного методу Ейлера для ODE. Умова стійкості для кроку градієнтного спуску — $\eta < 2/\lambda_{\max}(\mathbf{H})$.

<!--en:d38a9c2d-->
- **Генерування зразків оберненням зашумлення.** Броунівські збурення ($\sim \sqrt{dt}$) детерміновано згладжують $p_t(\mathbf{x})$ за рівнянням Фоккера — Планка в частинних похідних. Обернений процес веде від $\mathcal{N}(\mathbf{0}, \mathbf{I})$ до $p_{\text{data}}$.

<!--en:52e627fa-->
::: {.slide title="Три етапи математичного викладу в розділі §{num:chap_mdl-dynamics}"}

<!--en:c8dfc67f-->
[Структура розділу]{.kicker}

<!--en:6cc56c3f-->
- **Етап 1. Детерміновані ODE і потоки (§§{sec_mdl-odes-solvers}–§{num:sec_mdl-neural-odes-cnf}).** Єдиність розв’язку за теоремою Пікара — Ліндельофа, матрична експонента $e^{\mathbf{A}t}$, стійкість методів Рунге — Кутти за функцією $R(h\lambda)$, неперервне спряжене ODE і формула Ліувілля зі слідом матриці Якобі $\frac{d}{dt}\log p_t = -\operatorname{tr}\mathbf{J}$.

<!--en:fd6d1ff6-->
- **Етап 2. Стохастичний аналіз і перенесення густини (§§{sec_mdl-sdes}–§{num:sec_mdl-fokker-planck-probability-flow}).** Квадратична варіація $(dW)^2 = dt$, лема Іто, гауссівські ядра переходу процесу Орнштейна — Уленбека, рівняння Фоккера — Планка в частинних похідних, SDE Андерсона зі зворотним часом і ODE потоку ймовірності.

<!--en:6aa66c40-->
- **Етап 3. Навчання полів для генерування (§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}).** Узгодження градієнтів логарифмів густин через усунення шуму за методом Венсана, формула Твіді, DDPM і DDIM, умовне узгодження потоків (conditional flow matching, CFM) і Reflow.

<!--en:23ef19e0-->
::: {.slide title="Наскрізні контрольні приклади розділу"}

<!--en:05adf916-->
[Наскрізна лінія викладу]{.kicker}

<!--en:eee4fa07-->
- **Лінійні й жорсткі ODE.** На прикладах стійкого фокуса на площині ($\lambda = -0.5 \pm \mathrm{i}$) та жорсткої системи з двома згасними модами ($\mathrm{diag}(-50, -1)$) перевіряємо $e^{\mathbf{A}t}$, порядок методу RK4, спряжені змінні й граничні довжини кроку явних методів.

<!--en:0f0792e5-->
- **Стохастичні й мультимодальні приклади.** На процесі Орнштейна — Уленбека ($dX = -\theta X\,dt + g\,dW$) і двомодальній гауссівській суміші перевіряємо точні ядра переходу, градієнти логарифмів густин, SDE зі зворотним часом і кроки DDIM між рівнями шуму.

<!--en:83aba0c8-->
- **Двовимірний контрольний приклад перенесення.** Спарюємо точки набору «Два півмісяці» (Two Moons) зі зразками з $\mathcal{N}(\mathbf{0}, \mathbf{I})$. Вивчаємо перетини відрізків, теоретичний мінімум $C$ функції втрат CFM і випрямлення траєкторій методом Reflow.

<!--en:3cbdd1b1-->
::: {.slide title="Спільні рівняння для частинок, густин і обернення часу"}

<!--en:39418420-->
[Основні співвідношення]{.kicker}

<!--en:9e3e68f4-->
- **SDE у прямому та зворотному часі.** Обернення часу в рівнянні $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ дає $d\mathbf{X} = [\mathbf{f} - g^2\nabla\log p_t]\,dt + g\,d\bar{\mathbf{W}}$.

<!--en:30d78ab6-->
- **Детерміноване ODE потоку ймовірності.** Рівняння $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\nabla\log p_t(\mathbf{x})$ дає ті самі маргінальні густини $p_t(\mathbf{x})$, що й SDE, у всі моменти часу.

<!--en:ea5f1305-->
- **Основна тотожність.** Запис $\tfrac12 g^2\Delta p_t = \nabla\cdot(p_t \cdot \tfrac12 g^2\nabla\log p_t)$ дає змогу подати дифузію, описану лапласіаном, як детерміноване перенесення вздовж поля градієнта логарифма густини.

<!--en:09587a8c-->
::: {.slide title="Підготовка й варіанти читання розділу §{num:chap_mdl-dynamics}"}

<!--en:123f19cf-->
[Поради до читання]{.kicker}

<!--en:dcabe51c-->
- **Математична підготовка.** Розклади за власними значеннями й спектральні норми (§{chap_mdl-linear-algebra}), матриці Якобі для функцій кількох змінних, дивергенція й інтегрування частинами (§{chap_mdl-calculus}), а також умовні математичні сподівання для гауссівських розподілів (§{chap_mdl-probability-statistics}). Теорія міри не потрібна.

<!--en:f4de0fea-->
- **Оптимізація й моделі простору станів (§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}).** Точна дискретизація з утриманням нульового порядку для моделей простору станів (Mamba/S4), перехідне зростання в методі інерції через ненормальність матриці оновлення та чисельна жорсткість у градієнтному спуску.

<!--en:07b6eb34-->
- **Короткий шлях до дифузійних і потокових моделей.** Прочитайте **§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}** про потоки й методи Рунге — Кутти, **§{sec_mdl-sdes}** про лему Іто та ядро переходу процесу Орнштейна — Уленбека, **§{sec_mdl-fokker-planck-probability-flow}** про SDE зі зворотним часом і ODE потоку ймовірності та **§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}** про узгодження градієнтів логарифмів густин (score matching) і узгодження потоків.

<!--en:6fc2ec71-->
- **Додаткові теми.** Якщо вас цікавить насамперед генерування зображень, під час першого читання можете пропустити неперервний метод спряжених рівнянь (**§{sec_mdl-neural-odes-cnf}**) і теорію оптимального транспортування за Вассерштейном (**§{sec_mdl-flow-matching-transport}**).

<!--en:25a68c1e-->
# الديناميكيات: المعادلات التفاضلية والتدفقات التوليدية

<!--en:5b5ca6dc-->
تضيف شبكة البواقي تحديثًا صغيرًا إلى مدخلاتها في كل طبقة، ويدفع النزول التدرجي الأوزان نحو أسفل المنحدر خطوة بعد خطوة، ويحول نموذج الانتشار الضوضاء إلى صورة على امتداد حقل متجهات متعلَّم. والثلاثة كلها تقطّع معادلات تفاضلية، أي قواعد تحدد مدى سرعة تغير الحالة. ويترتب على ذلك مباشرةً سؤالان عمليان: ما أقل عدد من الخطوات تستطيع خوارزمية أخذ العينات أن تكتفي به، وكيف نتعلم اتجاه السرعة أو اتجاه دالة الدرجة من صور الأمثلة وحدها؟

<!--en:557aa4ba-->
تجيب إضافة الضوضاء تدريجيًا إلى صور التدريب عن السؤال الثاني من طرفه المعاكس. فمع أن كل جسيم مشوش يهيم على نحو لا يمكن التنبؤ به، تتطور كثافة السحابة كلها تطورًا حتميًا، وعكس ذلك التطور يعيد الضوضاء الغاوسية إلى بيانات. وتتوقف الفصول السابقة دون هذه الأدوات: فالانتشار العكسي يشتق مخططًا حسابيًا ثابتًا لا حل معادلة تفاضلية عادية (ordinary differential equation, ODE)، والاحتمال الساكن لا يتتبع الكثافات المتحركة، والزيادات البراونية التي من المرتبة $\sqrt{\Delta t}$ تكسر قاعدة السلسلة المعتادة.

<!--en:67dc6f1b-->
يتكشف الفصل على ثلاث مراحل. أولًا، تنقل معادلات ODE الحتمية حالات مفردة، بالحل المضبوط وبالحل العددي: فالنمط الأسرع تناقصًا يضع سقفًا لحجم الخطوة في النزول التدرجي وفي كل حالّ صريح من حالّات Runge–Kutta (:numref:`sec_mdl-euler-runge-kutta`)، في حين تتيح مسارات النقل الأكثر استقامة التوليد بخطوات قليلة (:numref:`sec_mdl-rectified-flow`). وفي الطريق تعطي معادلات ODE الخطية ذات المدخل العلاقة التكرارية في نماذج فضاء الحالات (:numref:`subsec_mdl-ode-driven-linear` و :numref:`sec_ssm`)، وتنتقل شبكات البواقي العميقة (:numref:`sec_resnet`) إلى المعادلات التفاضلية العادية العصبية (neural ODE) والتدفقات التطبيعية المستمرة (continuous normalizing flow، :numref:`sec_mdl-neural-odes-cnf`). ثانيًا، يصلح التفاضل والتكامل العشوائي (stochastic calculus) قاعدة السلسلة (:numref:`sec_mdl-sdes`) ويتتبع كثافات السحابة عبر معادلة Fokker–Planck، فيبين أن عكس الزمن لا يتطلب إلا *دالة الدرجة* (score)، وهي $\nabla \log p_t$ (:numref:`sec_mdl-fokker-planck-probability-flow`). ثالثًا، يتعلم انحدار المربعات الصغرى على أزواج مشوشة أو مستوفاة دالة الدرجة أو السرعة الهامشية مباشرةً، دون وسوم للحقل من الحقيقة المرجعية (:numref:`sec_mdl-score-matching-diffusion-flow` و :numref:`sec_mdl-flow-matching-transport`).

<!--en:518ab661-->
يمكن للقارئ المتجه مباشرةً إلى :numref:`chap_diffusion` أن يتخطى في القراءة الأولى طريقة المؤثر القرين المستمرة (:numref:`sec_mdl-adjoint-method`) والنقل الأمثل (:numref:`sec_mdl-ot-connection`). وتختبر معظم التجارب هنا خوارزميات أخذ العينات على حقول متجهات ذات صيغة مغلقة، كي نعزل أخطاء التقطيع عزلًا نظيفًا. ونفترض الإلمام بتحليل القيم الذاتية (:numref:`sec_mdl-eigendecompositions`) والمصفوفات اليعقوبية (:numref:`subsec_mdl-jacobian`) والاشتراط الغاوسي، دون نظرية القياس.

<!--en:5f1d3268-->
## الرموز {.unnumbered}

<!--en:a2267486-->
يسرد :numref:`tab_mdl-dyn-notation` الرموز التي تتكرر من قسم إلى آخر. ويعيد كل قسم ذكر ما يحتاج إليه منها، ويعرّف الحروف التي لا يستخدمها إلا مرة واحدة. وحيث يحمل حرف في الجدول معنيين، يبين صفه أين يصح كل منهما.

<!--en:78248bb3-->
:رموز فصل الديناميكيات.

<!--en:969fc472-->
| الرمز | المعنى | يرد أول مرة في |

<!--en:812595bb-->
| $\mathbf x(t)\in\mathbb R^d$ و $\dot{\mathbf x}$ | الحالة ومشتقها الزمني | :numref:`sec_mdl-odes-solvers` |

<!--en:b5c29849-->
| $\mathbf x_0$ | الحالة عند $t=0$: بداية خط السير؛ وفي عملية إضافة الضوضاء، نقطة بيانات | :numref:`sec_mdl-odes-solvers` |

<!--en:ad7aa4f0-->
| $\mathbf f(\mathbf x,t)$ | حقل المتجهات لمعادلة ODE؛ انجراف المعادلة التفاضلية العشوائية | :numref:`sec_mdl-odes-solvers` و :numref:`sec_mdl-sdes` |

<!--en:ffce713d-->
| $\Phi_t$؛ و $\Phi_{s\to t}$ | خريطة التدفق، أي $\Phi_t(\mathbf x_0)=\mathbf x(t)$؛ الخريطة التي تنقل الحالة في الزمن $s$ إلى الحالة في الزمن $t$ | :numref:`sec_mdl-odes-solvers` |

<!--en:5ba1410a-->
| $L$ | ثابت ليبشيتز للدالة $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:eaf73320-->
| $T$ | الزمن النهائي (الأفق) | :numref:`sec_mdl-odes-solvers` |

<!--en:1d00be30-->
| $\mathbf A$؛ و $\lambda_j=a_j+\mathrm i\,b_j$؛ و $\mathbf V$ و $\boldsymbol\Lambda$ | مصفوفة الحقل الخطي $\dot{\mathbf x}=\mathbf A\mathbf x$؛ قيمها الذاتية؛ مصفوفة المتجهات الذاتية والمصفوفة القطرية للقيم الذاتية | :numref:`sec_mdl-odes-solvers` |

<!--en:4fe1fce3-->
| $\lambda$ | قيمة ذاتية للمصفوفة $\mathbf A$ أو لمصفوفة يعقوبية؛ وفي خوارزميات أخذ العينات بزمن عكسي، المضاعف $\lambda g$ من سعة الضوضاء الذي تحقنه | :numref:`sec_mdl-odes-solvers` و :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:6d5a6d1a-->
| $\mathbf K$ | المصفوفة $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ للدوران $\dot{\mathbf x}=\mathbf K\mathbf x$ | :numref:`sec_mdl-odes-solvers` |

<!--en:0435ba08-->
| $\mathbf J$ | المصفوفة اليعقوبية للدالة $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:010cff50-->
| $\mathbf x^\star$ | نقطة ثابتة لحقل، أي $\mathbf f(\mathbf x^\star)=\mathbf 0$؛ وفي تدفق التدرج، نقطة حرجة للخسارة | :numref:`sec_mdl-odes-solvers` |

<!--en:f0264de4-->
| $\mathbf u(t)$ و $\mathbf B$ | مدخل ومصفوفته في المعادلة $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ | :numref:`sec_mdl-odes-solvers` |

<!--en:39bf118f-->
| $h$ و $t_n=nh$ و $\mathbf x_n$ | حجم الخطوة (ويُكتب $\Delta t$ في :numref:`sec_mdl-sdes` و :numref:`sec_mdl-fokker-planck-probability-flow`)، والشبكة الزمنية، والحالة عند $t_n$ (المضبوطة، أو ناتج تكرار الحالّ) | :numref:`sec_mdl-odes-solvers` و :numref:`sec_mdl-euler-runge-kutta` |

<!--en:1ec22aa7-->
| $\bar{\mathbf A}$ و $\bar{\mathbf B}$ | الخطوة المضبوطة مع إبقاء المدخل ثابتًا على امتداد $h$، أي $\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | :numref:`sec_mdl-odes-solvers` |

<!--en:13ffa0e2-->
| $R(z)$ و $z=h\lambda$ | دالة استقرار الحالّ | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:faee3d21-->
| $\varepsilon_n$ | الخطأ الكلي $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:abda2338-->
| $\mathcal L$ و $\eta$ و $\mathbf H$ | الخسارة ومعدل التعلم والمصفوفة الهيسية | :numref:`sec_mdl-odes-solvers` و :numref:`sec_mdl-euler-runge-kutta` |

<!--en:303f859c-->
| $N$ | عدد الخطوات حتى الزمن النهائي: خطوات الحالّ $n=1,\ldots,N$ حيث $Nh=T$ (ويكتب القسمان الأولان $n$ لهذا العدد أيضًا)؛ وفي :numref:`sec_mdl-score-matching-diffusion-flow` أيضًا مستويات الضوضاء $t=1,\ldots,N$ في نموذج DDPM | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:cd91af6e-->
| $\boldsymbol\theta$ | معلَمات الشبكة | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:80068c08-->
| $\mathbf a(t)$ | الحالة القرينة | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:7240586f-->
| $p_t$ | كثافة الحالة في الزمن $t$ | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:4bc87d8f-->
| $\boldsymbol\epsilon$ | في :numref:`sec_mdl-neural-odes-cnf`، المسبار العشوائي لمقدر أثر المصفوفة؛ ومن :numref:`sec_mdl-sdes` فصاعدًا، الضوضاء الغاوسية المعيارية، كما في $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$، ويكتبها :numref:`sec_mdl-flow-matching-transport` أيضًا $\mathbf x_1$، أي طرف الضوضاء | :numref:`sec_mdl-neural-odes-cnf` و :numref:`sec_mdl-sdes` |

<!--en:5d65b758-->
| $\mathbf X_t$ ($X_t$ في بُعد واحد) | حالة عملية عشوائية في الزمن $t$، وهي متغير عشوائي؛ و $\mathbf x$ قيمة يأخذها | :numref:`sec_mdl-sdes` |

<!--en:67e1a8a6-->
| $\mathbf W_t$ | الحركة البراونية | :numref:`sec_mdl-sdes` |

<!--en:38783c60-->
| $g$ و $g(t)$؛ و $\mathbf G$ | سعة الضوضاء في المعادلة التفاضلية العشوائية (معامل الانتشار فيها)، ثابتة أو متغيرة مع الزمن؛ مصفوفة الضوضاء | :numref:`sec_mdl-sdes` |

<!--en:7745aba9-->
| $\theta$ | معدل عملية Ornstein--Uhlenbeck، أي $dX=-\theta X\,dt+g\,dW$؛ وفي المثال القياسي من :numref:`sec_mdl-neural-odes-cnf`، معلَمة المعادلة $\dot x=\theta x$ | :numref:`sec_mdl-neural-odes-cnf` و :numref:`sec_mdl-sdes` |

<!--en:b708859e-->
| $\alpha_t$ و $\sigma_t$ | عامل المتوسط والانحراف المعياري للمتغير $\mathbf X_t$ بشرط $\mathbf X_0$؛ و $\sigma_t$ هو مستوى الضوضاء | :numref:`sec_mdl-sdes` |

<!--en:9116a1ed-->
| $\phi$ | دالة ملساء في الحالة: الدالة في توطئة إيتو ودالة الاختبار التي تقوم عليها معادلة Fokker--Planck (وفي مواضع أخرى زاوية) | :numref:`sec_mdl-sdes` |

<!--en:fcaf06cd-->
| $\psi$ | حقل قياسي أملس، في المقدمات الخاصة بالتفاضل والتكامل المتجهي | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d47a0041-->
| $\mathbf s_t=\nabla\log p_t$؛ و $\mathbf s_{\boldsymbol\theta}$ | دالة الدرجة؛ دالة الدرجة المتعلَّمة | :numref:`sec_mdl-fokker-planck-probability-flow` و :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0d1ec1c3-->
| $\mathbf u_t$؛ و $\mathbf u_{\boldsymbol\theta}$ | السرعة التي تنقل $p_t$ (سرعة تدفق الاحتمال)، ولا علاقة لها بالمدخل $\mathbf u(t)$؛ السرعة المتعلَّمة | :numref:`sec_mdl-fokker-planck-probability-flow` و :numref:`sec_mdl-flow-matching-transport` |

<!--en:89139d0b-->
| $\mathbf j$ | تيار الاحتمال | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:fff21276-->
| $\bar t=T-t$ | الساعة المعكوسة | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:2518d8d3-->
| $w_k$ و $r_k(\mathbf x)$ و $v_k$ | أوزان الخليط والمسؤوليات وتباينات المكونات | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d7526930-->
| $\beta(t)$؛ و $\beta_t$ و $\bar\alpha_t$ | معدل المعادلة التفاضلية العشوائية الحافظة للتباين؛ جدول الضوضاء في نموذج DDPM، وهو نحو $\beta(t)$ مضروبًا في الخطوة (ويُكتب $\beta_k$ في :numref:`sec_mdl-sdes`)، وجداؤه التراكمي $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$، وهو في رموزنا $\alpha_t^2$ | :numref:`sec_mdl-sdes` و :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:c6687a99-->
| $\bar{\mathbf x}_t$ و $\bar\sigma_t$ | إحداثيات DDIM: النقطة المعاد تحجيمها $\mathbf x_t/\sqrt{\bar\alpha_t}$ ونسبة الضوضاء إلى الإشارة فيها $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0175a508-->
| $w(t)$؛ و $\gamma$ | وزن مستوى الضوضاء $t$ في الخسارة؛ مقياس التوجيه | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:32b140c1-->
| $\pi$ | الاقتران: توزيع مشترك لأزواج من البيانات والضوضاء، ويسمى أيضًا المزاوجة | :numref:`sec_mdl-flow-matching-transport` |

<!--en:cc94fe75-->
| $\mathrm i$ و $\mathbf I$ | الوحدة التخيلية (بخط قائم) ومصفوفة الوحدة | في الفصل كله |

<!--en:109c4cb5-->
الديناميكيات: المعادلات التفاضلية والتدفقات العشوائية والنقل<br>**معادلات ODE وحالّاتها · معادلات ODE العصبية · معادلات SDE بصيغة إيتو · معادلة Fokker–Planck التفاضلية الجزئية · مطابقة الدرجة · مطابقة التدفق**

<!--en:525812b2-->
::: {.slide title="لماذا يحتاج التعلم العميق إلى ديناميكيات الزمن المستمر؟"}

<!--en:e02fdbdc-->
[الدافع]{.kicker}

<!--en:739b4546-->
- **المعماريات والمحسنات بوصفها خطوات أويلر:** كتلة شبكة ResNet، أي $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}(\mathbf{x}_l)$ ($h=1$)، والنزول التدرجي $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla\mathcal{L}$ ($h=\eta$) خطوات أويلر أمامية لمعادلة ODE، بسقف $\eta < 2/\lambda_{\max}(\mathbf{H})$.

<!--en:d38a9c2d-->
- **أخذ العينات التوليدي بعكس الضوضاء:** إضافة صدمات براونية ($\sim \sqrt{dt}$) تنعّم $p_t(\mathbf{x})$ تنعيمًا حتميًا عبر معادلة Fokker–Planck التفاضلية الجزئية، ويمكن عكس ذلك من $\mathcal{N}(\mathbf{0}, \mathbf{I})$ رجوعًا إلى $p_{\text{data}}$.

<!--en:52e627fa-->
::: {.slide title="خارطة الطريق الرياضية للفصل §{num:chap_mdl-dynamics} في ثلاث مراحل"}

<!--en:c8dfc67f-->
[معمارية الفصل]{.kicker}

<!--en:6cc56c3f-->
- **المرحلة 1: معادلات ODE الحتمية والتدفقات (§§{sec_mdl-odes-solvers}–§{num:sec_mdl-neural-odes-cnf}):** وحدانية Picard–Lindelöf وأسي المصفوفة $e^{\mathbf{A}t}$ ودالة الاستقرار $R(h\lambda)$ لطرق Runge–Kutta ومعادلة ODE القرينة المستمرة وقاعدة Liouville لأثر المصفوفة $\frac{d}{dt}\log p_t = -\operatorname{tr}\mathbf{J}$.

<!--en:fd6d1ff6-->
- **المرحلة 2: التفاضل والتكامل العشوائي وتدفق الكثافة (§§{sec_mdl-sdes}–§{num:sec_mdl-fokker-planck-probability-flow}):** التغير التربيعي $(dW)^2 = dt$ وتوطئة إيتو والنوى الغاوسية لعملية Ornstein–Uhlenbeck ومعادلة Fokker–Planck التفاضلية الجزئية ومعادلة SDE العكسية لدى Anderson ومعادلة ODE لتدفق الاحتمال.

<!--en:6aa66c40-->
- **المرحلة 3: تعلم الحقول التوليدية (§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}):** مطابقة درجة إزالة الضوضاء لدى Vincent وصيغة Tweedie ونموذجا DDPM/DDIM ومطابقة التدفق الشرطية وإعادة التدفق.

<!--en:23ef19e0-->
::: {.slide title="اختبارات معيارية مرافقة ملموسة يرتكز عليها الفصل"}

<!--en:05adf916-->
[الخيط التعليمي]{.kicker}

<!--en:eee4fa07-->
- **معادلات ODE الخطية والصلبة:** المصب الحلزوني المستوي ($\lambda = -0.5 \pm \mathrm{i}$) والتناقص الصلب ذو النمطين ($\mathrm{diag}(-50, -1)$) يختبران $e^{\mathbf{A}t}$ ومرتبة طريقة RK4 والقيم القرينة وسقوف الخطوة في الطرق الصريحة.

<!--en:0f0792e5-->
- **اختبارات معيارية عشوائية ومتعددة المناويل:** معادلة SDE لعملية Ornstein–Uhlenbeck، أي $dX = -\theta X\,dt + g\,dW$، والخليط الغاوسي ثنائي المنوال يختبران نوى الانتقال المضبوطة ودوال الدرجة ومعادلات SDE العكسية ووثبات DDIM.

<!--en:83aba0c8-->
- **اختبار معياري ثنائي الأبعاد للنقل:** بيانات الهلالين مقترنة بالتوزيع $\mathcal{N}(\mathbf{0}, \mathbf{I})$ تختبر القطع المستقيمة المتقاطعة وأرضية مطابقة التدفق الشرطية $C$ والتقويم بإعادة التدفق.

<!--en:3cbdd1b1-->
::: {.slide title="المعادلات الموحِّدة: الجسيمات والكثافات والعكس"}

<!--en:39418420-->
[القاموس الأساسي]{.kicker}

<!--en:9e3e68f4-->
- **معادلتا SDE الأمامية والعكسية:** المعادلة $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ تنعكس عبر $d\mathbf{X} = [\mathbf{f} - g^2\nabla\log p_t]\,dt + g\,d\bar{\mathbf{W}}$.

<!--en:30d78ab6-->
- **معادلة ODE الحتمية لتدفق الاحتمال:** المعادلة $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\nabla\log p_t(\mathbf{x})$ تتقاسم كل التوزيعات الهامشية $p_t(\mathbf{x})$.

<!--en:ea5f1305-->
- **المتطابقة الأساسية:** إعادة الكتابة $\tfrac12 g^2\Delta p_t = \nabla\cdot(p_t \cdot \tfrac12 g^2\nabla\log p_t)$ تحول الانتشار اللابلاسي إلى نقل حتمي على امتداد حقل دالة الدرجة.

<!--en:09587a8c-->
::: {.slide title="المتطلبات المسبقة ومسارات القراءة في الفصل §{num:chap_mdl-dynamics}"}

<!--en:123f19cf-->
[دليل الدراسة]{.kicker}

<!--en:dcabe51c-->
- **المتطلبات الرياضية المسبقة:** تحليل القيم الذاتية والمعايير الطيفية (§{chap_mdl-linear-algebra})، والمصفوفات اليعقوبية متعددة المتغيرات والتباعد والتكامل بالتجزئة (§{chap_mdl-calculus})، والتوقعات الشرطية الغاوسية (§{chap_mdl-probability-statistics}). ولا حاجة إلى نظرية القياس.

<!--en:f4de0fea-->
- **مسار التحسين ونماذج فضاء الحالات (§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}):** يغطي التقطيع المضبوط بالإمساك من المرتبة الصفرية لنماذج فضاء الحالات (Mamba/S4) والنمو العابر غير الناظمي في الزخم والصلابة العددية في النزول التدرجي.

<!--en:07b6eb34-->
- **المسار السريع إلى نماذج الانتشار والتدفق:** قراءة **§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}** للتدفقات وحالّات Runge–Kutta، و **§{sec_mdl-sdes}** لتوطئة إيتو ونواة Ornstein–Uhlenbeck، و **§{sec_mdl-fokker-planck-probability-flow}** لمعادلات SDE بزمن عكسي ومعادلة ODE لتدفق الاحتمال، و **§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}** لمطابقة الدرجة ومطابقة التدفق.

<!--en:6fc2ec71-->
- **تعمقات اختيارية:** يمكن تخطي طريقة المؤثر القرين المستمرة (**§{sec_mdl-neural-odes-cnf}**) ونظرية فاسرشتاين للنقل الأمثل (**§{sec_mdl-flow-matching-transport}**) في القراءة الأولى نحو توليد الصور.

<!--en:25a68c1e-->
# Dinamik: Diferansiyel Denklemler ve Üretici Akışlar

<!--en:5b5ca6dc-->
Bir artık ağ her katmanda girdisine küçük bir güncelleme ekler, gradyan inişi ağırlıkları adım adım yokuş aşağı iter ve bir difüzyon modeli öğrenilmiş bir vektör alanı boyunca gürültüyü bir görüntüye dönüştürür. Üçü de bir durumun ne kadar hızlı değiştiğini belirten kuralları, yani diferansiyel denklemleri ayrıklaştırır. Hemen ardından iki pratik soru gelir: bir örnekleyici en az kaç adımla yetinebilir ve hız ya da skor yönünü yalnızca örnek görüntülerden nasıl öğrenebiliriz?

<!--en:557aa4ba-->
Eğitim görüntülerine kademeli olarak gürültü eklemek ikinci soruyu ters uçtan yanıtlar. Her gürültülü parçacık öngörülemez biçimde gezinse de tüm bulutun yoğunluğu deterministik olarak evrilir ve bu evrimi tersine çevirmek Gauss gürültüsünü yeniden veriye dönüştürür. Önceki bölümler bu düzeneğin eşiğinde durur: geri yayılım bir ODE çözümü yerine sabit bir hesaplama çizgesinin türevini alır, durağan olasılık hareket eden yoğunlukları izlemez ve $\sqrt{\Delta t}$ mertebesindeki Brown artışları olağan zincir kuralını bozar.

<!--en:67dc6f1b-->
Bölüm üç aşamada açılır. İlk aşamada deterministik ODE'ler tekil durumları tam ve sayısal olarak taşır: en hızlı sönümlenen mod, gradyan inişinin ve her açık Runge-Kutta çözücüsünün adım büyüklüğüne üst sınır koyarken (:numref:`sec_mdl-euler-runge-kutta`), daha düz taşıma yolları az adımlı üretimi mümkün kılar (:numref:`sec_mdl-rectified-flow`). Yol boyunca sürülen doğrusal ODE'ler durum uzayı modellerinin yinelemesini verir (:numref:`subsec_mdl-ode-driven-linear`, :numref:`sec_ssm`) ve derin artık ağlar (:numref:`sec_resnet`) sinirsel ODE'lere ve sürekli normalleştirici akışlara geçer (:numref:`sec_mdl-neural-odes-cnf`). İkinci aşamada Itô hesabı zincir kuralını onarır (:numref:`sec_mdl-sdes`) ve Fokker-Planck denklemi aracılığıyla bulut yoğunluklarını izleyerek zamanda tersine çevirmenin yalnızca $\nabla \log p_t$ *skorunu* gerektirdiğini gösterir (:numref:`sec_mdl-fokker-planck-probability-flow`). Üçüncü aşamada gürültülü veya aradeğerlenmiş çiftler üzerindeki en küçük kareler regresyonu, gerçek referans alan etiketleri olmaksızın skoru veya marjinal hızı doğrudan öğrenir (:numref:`sec_mdl-score-matching-diffusion-flow`, :numref:`sec_mdl-flow-matching-transport`).

<!--en:518ab661-->
Doğrudan :numref:`chap_diffusion` konusuna yönelen okurlar ilk okumada sürekli eşlenik durum yöntemini (:numref:`sec_mdl-adjoint-method`) ve optimal taşımayı (:numref:`sec_mdl-ot-connection`) atlayabilir. Buradaki deneylerin çoğu, ayrıklaştırma hatalarını temiz biçimde yalıtabilmek için örnekleyicileri kapalı biçimli vektör alanları üzerinde sınar. Ölçü kuramına girmeden özayrışımları (:numref:`sec_mdl-eigendecompositions`), Jacobi matrislerini (:numref:`subsec_mdl-jacobian`) ve Gauss koşullamasını biliniyor kabul ediyoruz.

<!--en:5f1d3268-->
## Gösterim {.unnumbered}

<!--en:a2267486-->
:numref:`tab_mdl-dyn-notation` bir bölümden diğerine tekrar eden sembolleri sıralar. Her bölüm ihtiyaç duyduğu sembolleri yeniden belirtir ve yalnızca bir kez kullandığı harfleri kendi içinde tanımlar. Tablodaki bir harf iki farklı anlam taşıdığında ilgili satır her bir anlamın nerede geçerli olduğunu açıklar.

<!--en:78248bb3-->
:Dinamik bölümünün gösterimi.

<!--en:969fc472-->
| Sembol | Anlamı | İlk kullanıldığı yer |

<!--en:812595bb-->
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | durum ve zamana göre türevi | :numref:`sec_mdl-odes-solvers` |

<!--en:b5c29849-->
| $\mathbf x_0$ | $t=0$ anındaki durum: bir yörüngenin başlangıcı; gürültülendirme sürecinde bir veri noktası | :numref:`sec_mdl-odes-solvers` |

<!--en:ad7aa4f0-->
| $\mathbf f(\mathbf x,t)$ | bir ODE'nin vektör alanı; bir SDE'nin sürüklenmesi | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-sdes` |

<!--en:ffce713d-->
| $\Phi_t$; $\Phi_{s\to t}$ | akış haritası, $\Phi_t(\mathbf x_0)=\mathbf x(t)$; $s$ anındaki durumdan $t$ anındaki duruma gönderen dönüşüm | :numref:`sec_mdl-odes-solvers` |

<!--en:5ba1410a-->
| $L$ | $\mathbf f$ alanının Lipschitz sabiti | :numref:`sec_mdl-odes-solvers` |

<!--en:eaf73320-->
| $T$ | son zaman (bitiş ufku) | :numref:`sec_mdl-odes-solvers` |

<!--en:1d00be30-->
| $\mathbf A$; $\lambda_j=a_j+\mathrm i\,b_j$; $\mathbf V$, $\boldsymbol\Lambda$ | $\dot{\mathbf x}=\mathbf A\mathbf x$ doğrusal alanının matrisi; özdeğerleri; özvektörler matrisi ve özdeğerlerin köşegen matrisi | :numref:`sec_mdl-odes-solvers` |

<!--en:4fe1fce3-->
| $\lambda$ | $\mathbf A$ veya bir Jacobi matrisinin özdeğeri; ters zamanlı örnekleyicilerde ekledikleri gürültü genliğinin $\lambda g$ çarpanı | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:6d5a6d1a-->
| $\mathbf K$ | $\dot{\mathbf x}=\mathbf K\mathbf x$ dönmesinin $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ matrisi | :numref:`sec_mdl-odes-solvers` |

<!--en:0435ba08-->
| $\mathbf J$ | $\mathbf f$ alanının Jacobi matrisi | :numref:`sec_mdl-odes-solvers` |

<!--en:010cff50-->
| $\mathbf x^\star$ | bir alanın sabit noktası, $\mathbf f(\mathbf x^\star)=\mathbf 0$; gradyan akışında kaybın kritik noktası | :numref:`sec_mdl-odes-solvers` |

<!--en:f0264de4-->
| $\mathbf u(t)$, $\mathbf B$ | $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ denkleminde girdi ve matrisi | :numref:`sec_mdl-odes-solvers` |

<!--en:39bf118f-->
| $h$, $t_n=nh$, $\mathbf x_n$ | adım büyüklüğü (:numref:`sec_mdl-sdes` ve :numref:`sec_mdl-fokker-planck-probability-flow` içinde $\Delta t$ olarak yazılır), zaman ızgarası, $t_n$ anındaki durum (tam değer veya çözücü yinelemesi) | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:1ec22aa7-->
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | girdinin $h$ boyunca sabit tutulduğu tam adım, $\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | :numref:`sec_mdl-odes-solvers` |

<!--en:13ffa0e2-->
| $R(z)$, $z=h\lambda$ | bir çözücünün kararlılık fonksiyonu | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:faee3d21-->
| $\varepsilon_n$ | $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ küresel hatası | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:abda2338-->
| $\mathcal L$, $\eta$, $\mathbf H$ | kayıp, öğrenme oranı, Hesse matrisi | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:303f859c-->
| $N$ | son zamana kadarki adım sayısı: $Nh=T$ olmak üzere $n=1,\ldots,N$ çözücü adımları (ilk iki bölüm bu sayı için $n$ harfini de kullanır); :numref:`sec_mdl-score-matching-diffusion-flow` içinde ayrıca DDPM'nin $t=1,\ldots,N$ gürültü düzeyleri | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:cd91af6e-->
| $\boldsymbol\theta$ | ağ parametreleri | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:80068c08-->
| $\mathbf a(t)$ | eşlenik durum | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:7240586f-->
| $p_t$ | $t$ anındaki durum yoğunluğu | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:4bc87d8f-->
| $\boldsymbol\epsilon$ | :numref:`sec_mdl-neural-odes-cnf` içinde iz tahmin edicisinin rastgele sonda vektörü; :numref:`sec_mdl-sdes` ve sonrasında $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$ ifadesindeki standart Gauss gürültüsü (:numref:`sec_mdl-flow-matching-transport` bunu gürültü uç noktası olarak $\mathbf x_1$ biçiminde de yazar) | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |

<!--en:5d65b758-->
| $\mathbf X_t$ (tek boyutta $X_t$) | bir stokastik sürecin $t$ anındaki durumu olan rastgele değişken; $\mathbf x$ bunun aldığı bir değerdir | :numref:`sec_mdl-sdes` |

<!--en:67e1a8a6-->
| $\mathbf W_t$ | Brown hareketi | :numref:`sec_mdl-sdes` |

<!--en:38783c60-->
| $g$, $g(t)$; $\mathbf G$ | bir SDE'nin sabit veya zamana bağlı gürültü genliği (difüzyon katsayısı); gürültü matrisi | :numref:`sec_mdl-sdes` |

<!--en:7745aba9-->
| $\theta$ | $dX=-\theta X\,dt+g\,dW$ Ornstein-Uhlenbeck sürecinin hızı; :numref:`sec_mdl-neural-odes-cnf` skaler örneğinde $\dot x=\theta x$ denkleminin parametresi | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |

<!--en:b708859e-->
| $\alpha_t$, $\sigma_t$ | $\mathbf X_0$ verildiğinde $\mathbf X_t$ dağılımının ortalama çarpanı ve standart sapması; $\sigma_t$ gürültü düzeyidir | :numref:`sec_mdl-sdes` |

<!--en:9116a1ed-->
| $\phi$ | durumun düzgün bir fonksiyonu: Itô lemmasındaki fonksiyon ve Fokker-Planck denkleminin arkasındaki test fonksiyonu (diğer yerlerde bir açı) | :numref:`sec_mdl-sdes` |

<!--en:fcaf06cd-->
| $\psi$ | vektör analizi ön bilgilerinde düzgün bir skaler alan | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d47a0041-->
| $\mathbf s_t=\nabla\log p_t$; $\mathbf s_{\boldsymbol\theta}$ | skor; öğrenilmiş skor | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0d1ec1c3-->
| $\mathbf u_t$; $\mathbf u_{\boldsymbol\theta}$ | $p_t$ yoğunluğunu taşıyan hız (olasılık akışı hızı), $\mathbf u(t)$ girdisiyle ilgisizdir; öğrenilmiş hız | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-flow-matching-transport` |

<!--en:89139d0b-->
| $\mathbf j$ | olasılık akımı | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:fff21276-->
| $\bar t=T-t$ | ters çevrilmiş saat | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:2518d8d3-->
| $w_k$, $r_k(\mathbf x)$, $v_k$ | karışım ağırlıkları, sorumluluklar, bileşen varyansları | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d7526930-->
| $\beta(t)$; $\beta_t$, $\bar\alpha_t$ | varyansı koruyan SDE'nin hızı; DDPM gürültü çizelgesi, yaklaşık $\beta(t)$ çarpı adım büyüklüğü (:numref:`sec_mdl-sdes` içinde $\beta_k$ olarak yazılır) ve bizim $\alpha_t^2$ büyüklüğümüze eşit olan $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$ birikimli çarpımı | :numref:`sec_mdl-sdes`; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:c6687a99-->
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | DDIM koordinatları: yeniden ölçeklenmiş $\mathbf x_t/\sqrt{\bar\alpha_t}$ noktası ve gürültünün sinyale oranı olan $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0175a508-->
| $w(t)$; $\gamma$ | kayıpta $t$ gürültü düzeyinin ağırlığı; kılavuzlama ölçeği | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:32b140c1-->
| $\pi$ | kuplaj: veri ve gürültü çiftlerinin bileşik yasası, eşleştirme olarak da adlandırılır | :numref:`sec_mdl-flow-matching-transport` |

<!--en:cc94fe75-->
| $\mathrm i$, $\mathbf I$ | sanal birim (dik yazı tipiyle), birim matris | bölüm boyunca |

<!--en:109c4cb5-->
Dinamik: Diferansiyel Denklemler, Stokastik Akışlar ve Taşıma<br>**ODE'ler ve çözücüler · sinirsel ODE'ler · Itô SDE'leri · Fokker-Planck PDE'si · skor eşleştirme · akış eşleştirme**

<!--en:525812b2-->
::: {.slide title="Derin Öğrenme Neden Sürekli Zamanlı Dinamiğe İhtiyaç Duyar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:739b4546-->
- **Euler adımları olarak mimariler ve optimize ediciler:** Bir ResNet bloğu $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}(\mathbf{x}_l)$ ($h=1$) ve gradyan inişi $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla\mathcal{L}$ ($h=\eta$), $\eta < 2/\lambda_{\max}(\mathbf{H})$ ile sınırlanan bir ODE'nin ileri Euler adımlarıdır.

<!--en:d38a9c2d-->
- **Gürültüyü tersine çevirerek üretici örnekleme:** Brown darbeleri ($\sim \sqrt{dt}$) eklemek, $p_t(\mathbf{x})$ yoğunluğunu Fokker-Planck PDE'si üzerinden deterministik biçimde yumuşatır ve bu süreç $\mathcal{N}(\mathbf{0}, \mathbf{I})$ dağılımından $p_{\text{data}}$ dağılımına geri çevrilebilir.

<!--en:52e627fa-->
::: {.slide title="§{num:chap_mdl-dynamics} Numaralı Bölümün Üç Aşamalı Matematiksel Yol Haritası"}

<!--en:c8dfc67f-->
[Bölümün Mimarisi]{.kicker}

<!--en:6cc56c3f-->
- **Aşama 1: Deterministik ODE'ler ve akışlar (§§{sec_mdl-odes-solvers}–§{num:sec_mdl-neural-odes-cnf}):** Picard-Lindelöf teklik teoremi, $e^{\mathbf{A}t}$ matris üsteli, Runge-Kutta kararlılığı $R(h\lambda)$, sürekli eşlenik ODE'si ve Liouville iz kuralı $\frac{d}{dt}\log p_t = -\operatorname{tr}\mathbf{J}$.

<!--en:fd6d1ff6-->
- **Aşama 2: Itô hesabı ve yoğunluk akışı (§§{sec_mdl-sdes}–§{num:sec_mdl-fokker-planck-probability-flow}):** Karesel değişim $(dW)^2 = dt$, Itô lemması, Ornstein-Uhlenbeck Gauss çekirdekleri, Fokker-Planck PDE'si, Anderson ters SDE'si ve olasılık akışı ODE'si.

<!--en:6aa66c40-->
- **Aşama 3: Üretici alanların öğrenilmesi (§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}):** Vincent gürültü giderici skor eşleştirmesi, Tweedie formülü, DDPM/DDIM, koşullu akış eşleştirme ve Reflow.

<!--en:23ef19e0-->
::: {.slide title="Bölümü Taşıyan Somut Süregelen Ölçütler"}

<!--en:05adf916-->
[Pedagojik Omurga]{.kicker}

<!--en:eee4fa07-->
- **Doğrusal ve katı ODE'ler:** Düzlemsel sarmal çukur ($\lambda = -0.5 \pm \mathrm{i}$) ve katı iki modlu sönüm ($\mathrm{diag}(-50, -1)$); $e^{\mathbf{A}t}$ üstelini, RK4 mertebesini, eşlenik denklemleri ve açık adım tavanlarını sınar.

<!--en:0f0792e5-->
- **Stokastik ve çok modlu ölçütler:** Ornstein-Uhlenbeck SDE'si ($dX = -\theta X\,dt + g\,dW$) ve iki modlu Gauss karışımı; tam geçiş çekirdeklerini, skorları, ters SDE'leri ve DDIM adım aralıklarını sınar.

<!--en:83aba0c8-->
- **2B taşıma ölçütü:** $\mathcal{N}(\mathbf{0}, \mathbf{I})$ ile eşleştirilen iki hilal dağılımı; kesişen doğru parçalarını, koşullu akış eşleştirme tabanı $C$ değerini ve Reflow düzleştirmesini sınar.

<!--en:3cbdd1b1-->
::: {.slide title="Birleştirici Denklemler: Parçacıklar, Yoğunluklar, Ters Çevirme"}

<!--en:39418420-->
[Temel Sözlük]{.kicker}

<!--en:9e3e68f4-->
- **İleri ve ters SDE'ler:** $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ süreci, $d\mathbf{X} = [\mathbf{f} - g^2\nabla\log p_t]\,dt + g\,d\bar{\mathbf{W}}$ üzerinden tersine çevrilir.

<!--en:30d78ab6-->
- **Deterministik olasılık akışı ODE'si:** $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\nabla\log p_t(\mathbf{x})$ denklemi tüm $p_t(\mathbf{x})$ marjinallerini paylaşır.

<!--en:ea5f1305-->
- **Temel özdeşlik:** $\tfrac12 g^2\Delta p_t = \nabla\cdot(p_t \cdot \tfrac12 g^2\nabla\log p_t)$ yeniden yazımı, Laplace difüzyonunu skor alanı boyunca deterministik taşımaya dönüştürür.

<!--en:09587a8c-->
::: {.slide title="§{num:chap_mdl-dynamics} Numaralı Bölüm İçin Önkoşullar ve Okuma Yolları"}

<!--en:123f19cf-->
[Çalışma Rehberi]{.kicker}

<!--en:dcabe51c-->
- **Matematiksel önkoşullar:** Özayrışımlar ve spektral normlar (§{chap_mdl-linear-algebra}), çok değişkenli Jacobi matrisleri, diverjans ve kısmi integrasyon (§{chap_mdl-calculus}) ile Gauss koşullu beklentileri (§{chap_mdl-probability-statistics}). Ölçü kuramı gerekmez.

<!--en:f4de0fea-->
- **Optimizasyon ve durum uzayı modelleri yolu (§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}):** Durum uzayı modelleri (Mamba/S4) için tam sıfırıncı mertebe tutucu ayrıklaştırmalarını, momentumda normal olmayan geçici büyümeyi ve gradyan inişinde sayısal katılığı kapsar.

<!--en:07b6eb34-->
- **Difüzyon ve akış modellerine hızlı geçiş:** Akışlar ve Runge-Kutta çözücüleri için **§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}**, Itô lemması ve Ornstein-Uhlenbeck çekirdeği için **§{sec_mdl-sdes}**, ters zamanlı SDE'ler ve olasılık akışı ODE'si için **§{sec_mdl-fokker-planck-probability-flow}**, skor ve akış eşleştirme içinse **§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}** konularını okuyun.

<!--en:6fc2ec71-->
- **İsteğe bağlı derinlemesine konular:** Görüntü üretimine yönelik ilk okumada sürekli eşlenik durum yöntemini (**§{sec_mdl-neural-odes-cnf}**) ve Wasserstein optimal taşıma kuramını (**§{sec_mdl-flow-matching-transport}**) atlayabilirsiniz.

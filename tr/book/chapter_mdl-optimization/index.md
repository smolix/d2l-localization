<!--en:16ebb42e-->
# Optimizasyon

<!--en:38ad263e-->
Bu kitaptaki her sinir ağı aynı temel döngüyle eğitilir: kaybın gradyanını hesapla, ters yönde bir adım at ve tekrarla. :numref:`chap_optimization` içinde gerçek ağlar üzerinde momentumun, uyarlamalı adım büyüklüklerinin ve öğrenme oranı çizelgelerinin bu döngüye ne kattığını deneysel olarak görmüş, ancak üç soruyu açık bırakmıştık. Öğrenme oranı üzerinde neden katı bir üst sınır vardır? Bu sınırın güvenli biçimde altındaki bir adım bile neden sancılı derecede yavaş ilerleyebilir? Ve gradyan gürültüsü bir eğitim sürecinin durulmasını neden engeller?

<!--en:8b34c7c6-->
Optimizasyon kuramı bu soruların her birini amaç fonksiyonunun geometrisine bağlar. En dik eğrilik en büyük güvenli adım büyüklüğünü belirler; en dik eğriliğin en yatay eğriliğe oranı iterasyon sayısını belirler; dışbükeylik ise bir durağan noktanın küresel ölçekte en uygun olup olmadığına karar verir. Bu bölüm boyunca bir yönde diğerine göre bin kat daha dik olan $\tfrac12(x_1^2 + 1000\,x_2^2)$ dar çanağına tekrar tekrar döneceğiz: dik duvar boyunca güvenli kalan bir adım büyüklüğü, yatay vadi boyunca iterasyonu yerinden zar zor oynatır. :numref:`chap_optimization` uygulama ve ölçüme odaklanırken, bu bölüm kendi içinde bütünlüklü ispatları ve altta yatan geometriyi sunar.

<!--en:209bc91b-->
Bölüm üç kısımda ilerler. Tam gradyanlar altında :numref:`sec_mdl-gradient-based-optimization`, adım büyüklüğü tavanını ve iterasyon sayısını ispatlayıp momentumun eğrilik oranını nasıl kareköküyle değiştirdiğini gösterirken, :numref:`sec_mdl-convexity` durağan noktaların ne zaman küresel minimum olduğunu ortaya koyar; ikisinin arasında yer alan :numref:`sec_mdl-curvature-methods` ise eğriliği doğrudan modelleyen Newton yöntemini, Newton benzeri yöntemleri ve güven bölgesi yöntemlerini ele alır. Gürültülü gradyanlara geçildiğinde :numref:`sec_mdl-stochastic-gradient-methods`, sabit adımlı SGD'nin neden adım büyüklüğüyle orantılı bir gürültü tabanında takıldığını açıklar ve :numref:`sec_mdl-adaptive-stochastic-methods`, koordinat bazında ölçeklemeyi ve AdamW optimize edicisini ağır top momentumuna karşı sınar. Son olarak :numref:`sec_mdl-constrained-optimization-duality` ve :numref:`sec_mdl-lagrangian-duality`, norm bütçelerinin (:numref:`sec_weight_decay`) ardındaki KKT koşullarını, izdüşümleri, proksimal adımları ve dualiteyi geliştirir; :numref:`sec_mdl-numerical-stability-conditioning` ise kayan nokta hassasiyetini, yıkıcı sadeleşmeyi ve koşulluluğu (:numref:`sec_numerics`) çözümler.

<!--en:a64aa2fc-->
Okuyucunun gradyanlara ve Hesse matrislerine (:numref:`sec_mdl-multivariable_calculus`) yanı sıra özayrışımlara (:numref:`sec_mdl-eigendecompositions`) aşina olduğunu varsayıyoruz. Derin ağ kayıpları küresel ölçekte ne düzgün ne de dışbükey olduğundan, teoremlerimiz sınırları her bölümde açıkça belirtilen yerel modeller işlevi görür; iç nokta ve operatör bölme yöntemleri ise :numref:`sec_mdl-optimization-further-reading` içinde taranır.

<!--en:5f1d3268-->
## Gösterim {.unnumbered}

<!--en:b82469ac-->
Bu bölüm boyunca :numref:`tab_mdl-opt-notation` içinde özetlenen kuralları izliyoruz. Her bölüm en çok kullandığı sembolleri yeniden hatırlatır ve yalnızca tek bir bölüme özgü gösterimler ilk geçtikleri yerde tanıtılır.

<!--en:a81b9720-->
:Optimizasyon bölümünün sembolleri. Beş köşeli yıldız $\star$ bir optimumu, yıldız imi $*$ ise dışbükey eşleniği gösterir. Matrisler koyu yazılır.

<!--en:204b3fa2-->
| Sembol | Anlamı |

<!--en:49e186c6-->
| $f$, $\ell(\mathbf{w})$ | amaç fonksiyonu; ağırlıkların bir fonksiyonu olarak eğitim kaybı |

<!--en:df138c29-->
| $\mathbf{x}^\star$, $f^\star$ | bir minimize edici ve minimum değer |

<!--en:24179639-->
| $\nabla f$, $\nabla^2 f$, $\mathbf{g}_k$ | gradyan, Hesse matrisi; $k$. adımda kullanılan gradyan (veya stokastik gradyan) |

<!--en:c5aa368b-->
| $L$, $\mu$ | düzgünlük ve güçlü dışbükeylik sabitleri, $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ |

<!--en:95d715eb-->
| $\kappa = L/\mu$; $\kappa(\mathbf{A})$ | problemin koşul sayısı; bir matrisin koşul sayısı, $\sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$ |

<!--en:ed4d4734-->
| $\lambda_i$, $\lambda_{\max}(\mathbf{A})$ | bir Hesse matrisinin veya ikinci dereceden formun $\mathbf{A}$ matrisinin özdeğerleri |

<!--en:e8b62e6e-->
| $\eta$, $\beta$ | adım büyüklüğü (öğrenme oranı); momentum katsayısı |

<!--en:fea0fdff-->
| $k$, $t$ | iterasyon indisi; uyarlamalı yöntemlerde optimize edici adımı |

<!--en:87b65958-->
| $\epsilon$ | hedef doğruluk; Adam içinde bölmeyi sonlu tutan sabit |

<!--en:d63c6b79-->
| $n$, $d$, $\mathcal{B}$, $b$ | örnek sayısı; değişken sayısı; bir mini yığın ve büyüklüğü |

<!--en:5aaef151-->
| $\boldsymbol{\Sigma}$ | örnek başına gradyanın kovaryansı |

<!--en:78ad6c38-->
| $\mathbf{m}_t$, $\mathbf{v}_t$; $\beta_1$, $\beta_2$ | Adam'ın birinci ve ikinci moment kestirimleri; bunların sönüm oranları |

<!--en:d73d4dd2-->
| $\mathbf{P}$ | önkoşullayıcı: adım $-\eta\,\mathbf{P}^{-1}\mathbf{g}$ biçimindedir |

<!--en:4f3048e3-->
| $g_i$, $h_j$ | $g_i(\mathbf{x}) \le 0$ eşitsizlik kısıtları; $h_j(\mathbf{x}) = 0$ eşitlik kısıtları |

<!--en:ca9eefa8-->
| $\lambda$, $\nu$ | eşitsizlik ve eşitlik kısıtlarının çarpanları; $\lambda$ ayrıca $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ sönüm terimini ağırlıklandırır |

<!--en:ff8754d1-->
| $\mathcal{L}$, $q$ | Lagrange fonksiyonu; dual fonksiyon |

<!--en:4cce05c1-->
| $p^\star$, $d^\star$ | primal ve dual problemin optimal değerleri |

<!--en:0578cae4-->
| $f^*$ | $f$ fonksiyonunun dışbükey eşleniği |

<!--en:a986ab6b-->
| $\Pi_C$, $\mathrm{prox}_\psi$ | bir $C$ kümesi üzerine Öklid izdüşümü; $\psi$ fonksiyonunun proksimal operatörü |

<!--en:d6b729a4-->
| $u$, $\varepsilon_{\mathrm{mach}}$ | bir kayan nokta biçiminin birim yuvarlama hatası ve makine epsilonu, $u = \varepsilon_{\mathrm{mach}}/2$ |

<!--en:4901a14e-->
Derin Öğrenme İçin Matematik: Optimizasyon<br>**düzgünlük · koşul sayısı · momentum · eğrilik · dışbükeylik · stokastik gürültü · önkoşullama · dualite · sayısal kararlılık**

<!--en:6c116032-->
::: {.slide title="Her Eğitim Döngüsünün Açık Bıraktığı Üç Soru"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:5e9d67b7-->
- **Neden katı bir adım büyüklüğü tavanı vardır?** En dik yön boyunca $2/L$ sınırının ötesine adım atmak vadi duvarını aşar ve kaybı artırır.

<!--en:127c121a-->
- **Güvenli adımlar neden kaplumbağa hızıyla ilerler?** Eğrilikler $\kappa = L/\mu$ oranında farklılaştığında en dik duvar $\eta$ değerini sınırlarken en yatay yön yerinde sayar.

<!--en:35f258cb-->
- **Mini yığın gürültüsü neden $f^\star$ üzerinde durur?** Sabit adımlı SGD, kaybı $\propto \eta\sigma^2/b$ olan durağan bir gürültü yuvarına yerleşir.

<!--en:ee854171-->
::: {.slide title="Ortak Denektaşı: Kötü Koşullu Vadi"}

<!--en:311edefe-->
[Birleştirici Omurga]{.kicker}

<!--en:1bc16447-->
Her teorem $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ ($\mu = 1, L = 1000, \kappa = 1000$) üzerinde sınanır:

<!--en:278d6061-->
- **Birinci mertebe ölçeklenme:** Sabit adımlı gradyan inişi $6{,}908$ adım ($O(\kappa)$) sürerken, ağır top ve Nesterov momentumu $315$–$508$ adım ($O(\sqrt{\kappa})$) sürer.

<!--en:c7a78c17-->
- **Önkoşullama ve döndürme:** Tam Newton $1$ adımda bitirir. Eksenlerle hizalı Adam, gradyan inişinin $6{,}160$ adımda tamamladığı bir sınamada $22$–$48$ adımda $f < 10^{-8}$ düzeyine ulaşır; ancak $45^\circ$ döndürme köşegen ölçeklemeyi bozar.

<!--en:09955639-->
- **Stokastik gürültü tabanı:** Sabit adımlı SGD ($\eta = 10^{-3}, \sigma^2 = 1$), $7.5 \times 10^{-4}$ kayıp düzeyinde takılır.

<!--en:df538ea7-->
::: {.slide title="§{num:chap_mdl-optimization} Mimarisi: Üç Temel Kısım"}

<!--en:99e0030a-->
[Bölüm Yol Haritası]{.kicker}

<!--en:e26d048f-->
- **Kısım I: tam gradyanlar ve geometri (§§{sec_mdl-gradient-based-optimization}–§{num:sec_mdl-convexity}):** $L$-düzgünlük iniş lemması, $\kappa$ ile $\sqrt{\kappa}$ momentum yasası, Newton/BFGS/güven bölgeleri ve dışbükeylik garantileri.

<!--en:f19071c4-->
- **Kısım II: stokastik ve uyarlamalı yöntemler (§§{sec_mdl-stochastic-gradient-methods}–§{num:sec_mdl-adaptive-stochastic-methods}):** $1/b$ varyans yasası, durağan gürültü tabanları, Robbins–Monro çizelgeleri, AdamW ve matris önkoşullama (K-FAC, Muon).

<!--en:d86b44fa-->
- **Kısım III: kısıtlar, dualite ve sayısal analiz (§§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}):** KKT koşulları, izdüşümler, proksimal ISTA, Fenchel dualitesi ve kayan nokta koşulluluğu.

<!--en:8a49cc84-->
::: {.slide title="Temel Matematiksel Büyüklükler ve Gösterim"}

<!--en:edb10563-->
[Gösterim Başvurusu]{.kicker}

<!--en:77ffc341-->
- **Eğrilik ve koşulluluk:**
  - Sabitler $L$, $\mu$: Düzgünlük tavanı ve güçlü dışbükeylik tabanı, $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$.
  - Oran $\kappa = L/\mu$: Problemin koşul sayısı; bir $\mathbf{A}$ matrisi için $\kappa(\mathbf{A}) = \sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$.
  - Matris $\mathbf{P}$: Adımı $-\eta \mathbf{P}^{-1}\mathbf{g}_k$ biçiminde yeniden ölçekleyen önkoşullayıcı matris.

<!--en:931f118c-->
- **Stokastik ve uyarlamalı durum:**
  - Kovaryans $\boldsymbol{\Sigma}$, $b$: Örnek başına gradyan kovaryansı ve mini yığın büyüklüğü (gürültü gücü $\operatorname{tr}\boldsymbol{\Sigma}/b$).
  - Momentler $\mathbf{m}_t, \mathbf{v}_t$: $\beta_1, \beta_2$ sönüm çarpanlarına sahip birinci ve ikinci moment hareketli ortalamaları.

<!--en:982b93c9-->
- **Kısıtlar, dualite ve operatörler:**
  - Kısıtlar $g_i(\mathbf{x}) \le 0$, $h_j(\mathbf{x}) = 0$: $\lambda_i \ge 0$ ve $\nu_j$ çarpanlarına sahip eşitsizlik ve eşitlik kısıtları.
  - Dualite $\mathcal{L}$, $q$, $p^\star$, $d^\star$: Lagrange fonksiyonu, dual fonksiyon, primal optimum ve dual optimum ($d^\star \le p^\star$).
  - Operatörler $f^*$, $\Pi_C$, $\mathrm{prox}_\psi$: Dışbükey eşlenik, $C$ üzerine Öklid izdüşümü ve proksimal operatör.

<!--en:bbf53d98-->
- **Kayan nokta hassasiyeti:**
  - Hassasiyet $\varepsilon_{\mathrm{mach}} = 2^{-p}$, $u = 2^{-p-1}$: $p$ mantis biti için makine epsilonu ve birim yuvarlama hatası.

<!--en:15d021a2-->
::: {.slide title="Bu Bölümde Nasıl İlerlemeli?"}

<!--en:123f19cf-->
[Çalışma Rehberi]{.kicker}

<!--en:b0bf7ff5-->
- **Temel çekirdek (§{sec_mdl-gradient-based-optimization} ve §{sec_mdl-convexity}):** $2/L$ adım tavanı, $\sqrt{\kappa}$ momentum hızlanması, teğet alt sınırları, Jensen eşitsizliği ve küresel yakınsama hızları için buradan başlayın.

<!--en:cd160025-->
- **Derin öğrenmenin temel araçları (§{sec_mdl-stochastic-gradient-methods} ve §{sec_mdl-adaptive-stochastic-methods}):** SGD gürültü tabanları, kosinüs/WSD çizelgeleri, Adam ölçek değişmezliği, ayrıştırılmış AdamW ve Muon için sıradaki durağınız burası olsun.

<!--en:a87c8e25-->
- **İhtiyaca göre derinlemesine incelemeler (§{sec_mdl-curvature-methods}, §§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}):** L-BFGS/güven bölgeleri, KKT/izdüşümler/ISTA, Fenchel dualitesi ve `bf16` sayısal kararlılığı için başvurun.

<!--en:4c69064d-->
# Üretici Çekişmeli Ağlar

<!--en:ff27bff3-->
100 boyutlu rastgele bir $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ vektörü çektiğimizi ve bir görüntü üretmek üzere bunu bir $G(\mathbf{z})$ sinir ağından geçirdiğimizi varsayalım. Böyle bir üretici ağını yazmak yalnızca birkaç satır kod alır; asıl zorluk onu eğitmektir. Gözlemlenen etiketlerin veya belirteçlerin log-olabilirliğini en üst düzeye çıkaran sınıflandırıcıların ya da otoregresif dil modellerinin aksine, doğrudan bir üretici en üst düzeye çıkarılacak açık bir $q(\mathbf{x})$ yoğunluğu olmaksızın görüntüler üzerinde örtük bir dağılım tanımlar. Kendisinden örnek çekebildiğimiz ancak olabilirliğini hesaplayamadığımız bir üretici modeli nasıl eğitebiliriz?

<!--en:9cc971e5-->
Bir sınıflandırıcının yalnızca örneklerden yola çıkarak iki dağılımı nasıl karşılaştırabildiğini daha önce görmüştük. :numref:`subsec_covariate-shift-correction` içinde ortak değişken kaymasını düzeltirken, eğitim girdilerini test girdilerinden ayırt etmek üzere ikili bir sınıflandırıcı eğitmiştik ve bunun en uygun lojiti iki dağılım arasındaki log yoğunluk oranını geri kazanmıştı. :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` bu iki örneklemli karşılaştırmayı üretici bir eğitim ilkesine dönüştürdü: bir *üretici çekişmeli ağda* (GAN), *ayırt edici* (veya *eleştirmen*) $D$ gerçek veriyi üretilmiş örneklerden ayırmak üzere eğitilirken, *üretici* $G$ ayırt edicinin gerçek veriden ayıramayacağı örnekler üretmek üzere eğitilir. Ayırt edicinin gradyanları aracılığıyla üretici, hiçbir yoğunluk açıkça yazılmadan kendi örneklerinin veri dağılımına kıyasla nerede aşırı veya eksik temsil edildiğini öğrenir.

<!--en:3a0ca300-->
Difüzyon ve akış eşleştirme modelleri (:numref:`chap_diffusion`) genel amaçlı görüntü bireşiminde tek başına kullanılan GAN'ların yerini büyük ölçüde almış olsa da çekişmeli amaçlar modern üretici sistemlerin temel bir bileşeni olmayı sürdürür; gizil difüzyon modellerinin arkasındaki gizil otokodlayıcıları, sinirsel ses vokoderlerini ve çok adımlı difüzyon öğretmenlerinden damıtılan tek adımlı üreticileri eğitmekte kullanılır.

<!--en:97299268-->
Bu bölüm çekişmeli modellemeyi üç aşamada geliştirir. Amaçlar ve ıraksamalarla başlıyoruz: :numref:`sec_basic_gan` en uygun log kayıplı ayırt ediciyi, onun Jensen–Shannon ıraksamasını ve doyuma ulaşmayan üretici kaybını türetir; :numref:`sec_gan_objectives` bu çerçeveyi $f$-ıraksamalarına ve integral olasılık metriklerine (Maksimum Ortalama Uyuşmazlık ve Wasserstein-1 uzaklığı) genelleştirir; :numref:`sec_gan_relativistic` ise Bradley–Terry sıralamasına dayalı göreceli eşleştirilmiş eleştirmenleri (RpGAN) tanıtır. Ardından :numref:`sec_gan_convergence`, Dirac-GAN üzerinde minimaks eğitim dinamiklerini inceleyerek düzenlileştirilmemiş güncellemelerin neden döndüğünü veya dışa doğru sarmal çizdiğini ve sıfır merkezli gradyan cezalarının ($R_1$ ve $R_2$) R3GAN tarifini :cite:`Huang.Gokaslan.Kuleshov.ea.2024` nasıl kararlı hale getirdiğini gösterir. Son olarak :numref:`sec_dcgan` ve :numref:`sec_gan_conditional`, öznitelik uzayı değerlendirme ölçütleri (FID, KID ve $k$-NN kesinlik ile duyarlılığı) eşliğinde evrişimli ve izdüşümlü koşullama mimarilerini görüntü bireşimine ölçeklendirirken, :numref:`sec_gan_beyond` çekişmeli eleştirmenlerin difüzyon damıtımında, görüntü belirteçleyicilerinde ve konuşma vokoderlerinde koşullu ortalama bulanıklaşmasını nasıl önlediğini açıklar.

<!--en:5f1d3268-->
## Gösterim {.unnumbered}

<!--en:12d973c1-->
:numref:`tab_gan_notation` bu bölüm boyunca kullanılan gösterimi özetler. Iraksamalar ve entropiler nat cinsinden ölçülür ve :numref:`chap_mdl-information-theory` kurallarını izler: $D_{\textrm{KL}}$ Kullback–Leibler ıraksamasını, $\mathrm{JS}$ Jensen–Shannon ıraksamasını, $H$ diferansiyel veya ayrık entropiyi ve $H_b(t)$ ise parametresi $t$ olan bir Bernoulli dağılımının ikili entropisini gösterir.

<!--en:bdf56af1-->
:Bu bölümde kullanılan gösterim.

<!--en:e31ebed0-->
| sembol | anlamı | ilk kullanım | yaygın alternatif |

<!--en:800c3ddf-->
| $p$, $q$, $m = \tfrac12(p + q)$ | veri, üretici ve dengeli karışım yoğunlukları | :numref:`sec_basic_gan` | $p_{\textrm{data}}$, $p_g$ |

<!--en:3f5823cd-->
| $x \sim p$, $x' \sim q$; $y \in \{0, 1\}$ | gerçek örnek, üretilmiş örnek ve kaynak etiketi ($1$ = gerçek) | :numref:`sec_basic_gan` | |

<!--en:a1a1f280-->
| $z \in \mathbb{R}^{d_z}$, $G$ | gizil vektör ve üretici ağı ($x' = G(z)$) | :numref:`sec_basic_gan` | |

<!--en:86426113-->
| $D$; $V(D)$ | eleştirmen/ayırt edici gerçeklik lojiti; minimaks değer fonksiyonu | :numref:`sec_basic_gan` | |

<!--en:4ad45273-->
| $\rho = p/q$, $\lambda = \log(p/q)$ | yoğunluk oranı ve log yoğunluk oranı | :numref:`sec_basic_gan` | |

<!--en:b3a5ee6c-->
| $w_{\textrm{sat}}$, $w_{\textrm{ns}}$, $w_{\textrm{Rp}}$ | örnek başına üretici gradyan ağırlıkları (doyuma ulaşan, doyuma ulaşmayan, göreceli) | :numref:`sec_basic_gan`, :numref:`sec_gan_relativistic` | |

<!--en:36ed181b-->
| $\eta = p/(p + q)$ | Bayes sınıf sonsal olasılığı $P(y = 1 \mid x)$ | :numref:`sec_gan_objectives` | |

<!--en:6dccf4fe-->
| $\ell$, $L(\eta)$, $\Delta_\ell(p, q)$ | marj getirisi, koşullu Bayes riski ve Bayes risk açığı | :numref:`sec_gan_objectives` | |

<!--en:c0a0882c-->
| $D_f(p \,\|\, q)$; $k(x, x')$ | dışbükey $f$ fonksiyonlu $f$-ıraksaması; pozitif tanımlı çekirdek | :numref:`sec_gan_objectives` | |

<!--en:a28ded29-->
| $\Phi(D)$, $d_{\mathrm{Rp}}(p, q)$ | göreceli eşleştirme amacı ve eşleştirme ıraksaması | :numref:`sec_gan_relativistic` | |

<!--en:c7f6845e-->
| $R_1$, $R_2$; $\gamma$ | gerçek ve üretilmiş örneklerde sıfır merkezli gradyan cezaları; ceza ağırlığı | :numref:`sec_gan_convergence` | |

<!--en:27a93164-->
| $c$, $e_c$, $\phi(x)$ | koşullandırma değişkeni, koşul gömmesi ve öznitelik gösterimi | :numref:`sec_dcgan`, :numref:`sec_gan_conditional` | |

<!--en:61f230be-->
Üretici Çekişmeli Ağlar<br>**örtük yoğunluk kestirimi · minimaks iki örneklemli oyunlar · $f$-ıraksamaları ve IPM'ler · dönel dinamikler ve gradyan cezaları · koşullu üretim ve algısal eleştirmenler**

<!--en:84462dec-->
::: {.slide title="Olabilirlik Olmadan Örtük Üreticilerin Eğitimi"}

<!--en:86e68ef5-->
[Temel Problem]{.kicker}

<!--en:42ff4ccf-->
**Örtük bir üretici**, gizil bir $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$ ($d_z = 100$) vektörü çeker ve tek bir ileri geçişte $\mathbf{x}' = G(\mathbf{z}) \in \mathbb{R}^{d_x}$ görüntüsü üretir; böylece en üst düzeye çıkarılacak hesaplanabilir bir $q(\mathbf{x})$ yoğunluğu olmaksızın bir örnekleme yordamı tanımlar:

<!--en:65e2309c-->
- **Düşük boyutlu manifold desteği:** $100$ gizil koordinatı $784$ (Fashion-MNIST) veya $12{,}288$ ($64 \times 64$ RGB) piksele eşlemek, üretilen örnekleri Lebesgue yoğunluğu bulunmayan ince bir yüzey üzerinde yoğunlaştırır.

<!--en:885abde9-->
- **Olabilirlik neden yanıltır (Theis vd., 2016):** Gerçek yoğunluğu $99\%$ gürültüyle karıştırmak, yani $\tilde{p} = 0.01\,p_{\textrm{data}} + 0.99\,p_{\textrm{noise}}$, $\log \tilde{p}(\mathbf{x}) \ge \log p_{\textrm{data}}(\mathbf{x}) - \log 100$ bağıntısını sağlar; böylece $99\%$ saf gürültü yayarken en uygun modele $4.6$ nat kadar yaklaşır (görüntülerdeki binlerce nat içinde).

<!--en:c68320d4-->
- **Temel fikir:** Olabilirlik hesabını, üretilen örnekleri doğrudan inceleyen öğrenilmiş bir **iki örneklemli eleştirmen** $D$ ile değiştirin.

<!--en:94639566-->
::: {.slide title="Yoğunluk Oranı Kestirimi Olarak İki Örneklemli Sınıflandırma"}

<!--en:fa562a5e-->
[Temel Mekanizma]{.kicker}

<!--en:7d022792-->
Goodfellow vd. (2014), bir **üretici** $G$ ile bir **ayırt ediciyi (eleştirmeni)** $D$ karşı karşıya getirerek iki örneklemli ikili sınıflandırmayı üretici bir eğitim ilkesine dönüştürdü:

<!--en:f1fa3993-->
- **Dengeli iki örneklemli oyun:** Her biri $\frac{1}{2}$ önsel olasılıkla olmak üzere gerçek $x \sim p$ çekimlerini $y = 1$ ve üretilmiş $x' = G(z) \sim q$ çekimlerini $y = 0$ ile etiketleyin.

<!--en:798e5da2-->
- **En uygun eleştirmen log yoğunluk oranını geri kazanır:** İkili log kaybını en aza indirmek $\sigma(D^\star(x)) = \frac{p(x)}{p(x) + q(x)}$ Bayes sonsal olasılığını verir; dolayısıyla en uygun lojit şudur:
  $$D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$$

<!--en:88707ffb-->
- **Yoğunluksuz gradyanlar:** $D$ üzerinden geriye yayılım, üretilen $x' = G(z)$ örneklerini $\nabla_x D(x')$ yönünde yukarı iterek olasılık kütlesini aşırı temsil edilen bölgelerden ($q > p \implies D^\star < 0$) eksik temsil edilen bölgelere ($p > q \implies D^\star > 0$) taşır.

<!--en:c2d36363-->
::: {.slide title="Her Çekişmeli Oyunun Üç Tasarım Ekseni"}

<!--en:69ffac88-->
[Birleştirici Çerçeve]{.kicker}

<!--en:657ede69-->
- **Klasik minimaks neden doyuma ulaşır:** Üretilen örnekler veri desteğini kaçırdığında, $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ ifadesi sıfırlanan gradyanla birlikte $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ nat düzeyinde düzleşir.

<!--en:5dfbaa42-->
- **Üç dik değişiklik:** Her GAN amacı eleştirmenin neyi kestirdiğini ($D^\star(\lambda)$ ile tanık $T$), örneklerin nasıl puanlandığını (tek örnek ile Bradley–Terry çiftleri) veya eleştirmen gradyanlarının nasıl düzenlileştirildiğini ($R_1 + R_2$) değiştirir.

<!--en:90fe55c9-->
- **Modernleştirilmiş R3GAN tarifi (Huang vd., 2024):** BatchNorm kullanmadan dönel dinamikleri sönümlemek için ikili sıralamayı (`RpGAN`) sıfır merkezli $R_1 + R_2$ cezalarıyla birleştirir.

<!--en:adf10ab6-->
::: {.slide title="§{num:chap_gans} İçin Yol Haritası: Kuram, Dinamikler ve Sistemler"}

<!--en:88710d83-->
[Mimari ve Matematiksel Yol Haritası]{.kicker}

<!--en:f8aad7b5-->
- **I. Kısım: Amaçlar ve ıraksamalar (§§{sec_basic_gan}–§{num:sec_gan_relativistic}):** Log kayıplı yoğunluk oranı kestirimi ($D^\star = \log(p/q)$) ve doyuma ulaşmayan ağırlıklardan ($2\,D_{\textrm{KL}}(m \,\|\, p)$), $f$-ıraksamalarına, IPM'lere ($W_1$, MMD) ve göreceli eşleştirmeye ($d_{\mathrm{Rp}}$).

<!--en:5d265cc3-->
- **II. Kısım: Dinamikler ve yakınsama (§{sec_gan_convergence}):** Cezasız minimaks adımlarının Dirac-GAN üzerinde neden yörüngede döndüğü veya dışa doğru sarmal çizdiği ve sıfır merkezli $R_1 + R_2$ cezalarının Jacobi matrisinin özdeğerlerini açık sol yarı düzleme nasıl kaydırdığı.

<!--en:03c5e235-->
- **III. Kısım: Görüntüler, koşullandırma ve uygulamalar (§§{sec_dcgan}–§{num:sec_gan_beyond}):** DCGAN ve normalleştirmesiz omurgalar, FID/KID ile $K$-NN kesinlik/duyarlılığı, izdüşümlü eleştirmenler ve difüzyon damıtımı (ADD/DMD2).

<!--en:72b72fbb-->
::: {.slide title="Ortak Karşılaştırma Ölçütleri ve Çalışma Rehberi"}

<!--en:05adf916-->
[Pedagojik İzlek]{.kicker}

<!--en:2d86ef20-->
- **Tam yoğunluklu 2B Gauss dağılımları ve karışımları (§{sec_basic_gan}–§{num:sec_gan_relativistic}):** Eleştirmen lojitlerini analitik $\lambda(x) = \log(p(x)/q(x))$ ile denetleyin ve üretici uyumunu tam $D_{\textrm{KL}}(q \,\|\, p)$ ve $\mathrm{JS}(p, q)$ natı cinsinden ölçün.

<!--en:ea8a9616-->
- **25 Gausslu $5 \times 5$ ızgara (§{sec_gan_convergence}):** Mod düşmesini ikili sıralamanın mı yoksa $R_1 + R_2$ gradyan cezalarının mı ortadan kaldırdığını yalıtın.

<!--en:4e8f8ee1-->
- **Görüntü ve koşullu bireşim (§{sec_basic_gan}, §{sec_dcgan}–§{num:sec_gan_conditional}):** Fashion-MNIST ($28 \times 28$), Pokémon çizimleri ($64 \times 64$) ve 10 sınıflı CIFAR-10 ($32 \times 32$).

<!--en:9c0b1285-->
- **İki modlu regresyon ve damıtma (§{sec_gan_beyond}):** Tam kapalı biçimli gürültü giderici öğretmene sahip iki bantlı $x = c \pm 1 + 0.05\,\xi$ karşılaştırma ölçütü.

<!--en:e9d832ba-->
::: {.slide title="Kavram Kontrolü: Çekişmeli Formülasyonda Yol Bulma"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:d36a1bfa-->
Bölüm genel bakışındaki üç temel senaryo üzerinde sezginizi sınayın:

<!--en:ba1c76c2-->
1. **En uygun eleştirmen lojitini okuma:** En uygun bir log kayıplı eleştirmen $x_1$ noktasında $D^\star(x_1) = 1.2$ ve $x_2$ noktasında $D^\star(x_2) = -2.0$ döndürüyor. Her noktadaki $p(x)/q(x)$ yoğunluk oranı nedir ve üretici hangi noktanın yakınında örnek yoğunluğunu azaltmalıdır?

<!--en:97370dc0-->
2. **Üç hata modunu tanılama:** Eğitim sırasında şunları gözlemliyorsunuz: (a) üretilen örnekler veriden uzakta duruyor ve üretici gradyanları neredeyse sıfır; (b) her iki kayıp da denge yakınında gezinirken üretilen örnekler bir döngü içinde dönüyor; (c) bir *"kuş"* istendiğinde her zaman birebir aynı tipik kuş dönüyor. Bölümdeki hangi mekanizma her bir belirtiyi ele alır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:0ece88d0-->
1. $D^\star(x) = \log(p(x)/q(x))$ olduğundan, $p(x_1)/q(x_1) = e^{1.2} \approx \mathbf{3.32}$ (gerçek veri $3.3\times$ daha yoğun) ve $p(x_2)/q(x_2) = e^{-2.0} \approx \mathbf{0.135}$ (üretici $\approx 7.4\times$ fazla yoğun) bulunur. Üretici olasılık kütlesini **$x_2$** noktasından uzaklaştırıp **$x_1$** noktasına doğru taşımalıdır.

<!--en:11e01bae-->
2. **(a)** Reddedilen örneklerin ($D(x') \ll 0$) birim gradyan ağırlığını koruması için **doyuma ulaşmayan üretici kaybı** (§{sec_basic_gan}) veya düzgün/cezalı eleştirmen (§{sec_gan_objectives}) kullanın. **(b)** Dönel minimaks dinamiklerini sönümlemek için **sıfır merkezli $R_1 + R_2$ gradyan cezaları** (§{sec_gan_convergence}) ve üstel hareketli ortalama (**EMA**, §{sec_dcgan}) ekleyin. **(c)** Yüksek sınıflandırıcı hizalamasının gizlediği sınıf içi mod çökmesini yakalamak için **sınıf başına $K$-NN duyarlılığı** (§{sec_gan_conditional}) ölçün.

<!--en:a8dec3da-->
::: {.slide title="Özet: Temel Gösterim ve Bölüm Sentezi"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:203ebc5e-->
- **İki örneklemli tanım kümesi ve log-oran:** Gerçek $x \sim p$ çekimleri ile üretilmiş $x' = G(z) \sim q$ çekimleri, en uygun eleştirmen hedefi $\lambda(x) = \log(p(x)/q(x))$ ve Bayes sonsal olasılığı $\eta(x) = \sigma(\lambda(x))$ ile dengeli $m = \frac{1}{2}(p + q)$ karışımını oluşturur.

<!--en:6a8cae73-->
- **Örnek başına üretici ağırlıkları:** $\nabla_\theta D(G_\theta(z))$ gradyanını $w_{\textrm{sat}} = \sigma(D(x'))$, $w_{\textrm{ns}} = \sigma(-D(x'))$ veya kaydırmaya değişmez $1 - w_{\textrm{Rp}} = \mathbb{E}_p[\sigma(D(x) - D(x'))]$ ile yeniden ölçeklendirir.

<!--en:be63adec-->
- **Denge sönümlemesi:** Sıfır merkezli $R_1 + R_2 = \frac{\gamma}{2}(\mathbb{E}_p\|\nabla_x D\|^2 + \mathbb{E}_q\|\nabla_{x'} D\|^2)$ cezaları minimaks yörüngelerini kararlı kılarken $q = p$ dengesinde ($\nabla_x D^\star = \mathbf{0}$) sıfırlanır.

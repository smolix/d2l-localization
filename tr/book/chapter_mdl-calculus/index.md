<!--en:9cff79a7-->
# Kalkülüs ve Otomatik Türev Alma

<!--en:dd6404e4-->
Bu kitap boyunca bir sinir ağını eğitmek hep aynı ritmi izler: bir kayıp değeri hesaplar, çerçeveden bunun gradyanını ister ve her ağırlığı yokuş aşağı küçük bir adım kaydırırız. Şimdiye dek bu döngünün nasıl çalıştığına dair iki doğal soruyu sormak için duraksamadan ona güvendik. İlk olarak, öğrenme oranını iki katına çıkardıktan sonra bir eğitim çalışmasının aniden ıraksadığını varsayalım. Gradyanın kendisi hâlâ doğrudur ama atılan adım bizi yerel eğimin kaybı güvenilir biçimde öngördüğü küçük komşuluğun dışına taşımıştır. Bu doğrusal yaklaşıklamaya ne ölçüde güvenilebilir? İkinci olarak, gradyanın ne kadar şaşırtıcı derecede ucuz olduğuna dikkat edin. Yüz milyon ağırlığı tek tek ufakça oynatarak her eğimi tahmin etmek yüz milyon ileri geçiş gerektirirdi; oysa tek bir geri geçiş çağrısı, yalnızca birkaç ileri geçiş maliyetiyle bunların tamamını döndürür. Bu nasıl mümkündür?

<!--en:5fec5b3b-->
Her iki soru da on yedinci yüzyılda Newton ve Leibniz sürekli değişimin nasıl ölçüleceğini ve sonsuz sayıda küçücük parçanın nasıl toplanacağını sorduğunda doğan kalkülüse aittir. Geliştirdikleri iki aracın, yani türev ile integralin birbirinin tersidir. Derin öğrenmede türev, mevcut ağırlıklarımızın yakınında kayıp yüzeyinin en iyi doğrusal modelini sağlar ve kayıp değerinin kendisi dışında bir optimize edicinin gördüğü tek bilgidir. İntegral ise veriler veya ağırlıklar rastgele olduğu anda devreye girer: bir olasılık ya da beklenen kayıp bir eğrinin altındaki alandır ve politika gradyanları (:numref:`sec_policygradient`) gibi yöntemler bu integrali bizzat örnekleme yaptıkları dağılıma göre türevlemek zorundadır.

<!--en:5fa04170-->
Kitabın önceki kısımlarında temel türev alma kurallarını verdik (:numref:`sec_calculus`) ve otomatik türev almayı hazır bir araç olarak kullandık (:numref:`sec_autograd`). Ana bölümler bundan fazlasını gerektirmediğinden, elinizdeki bu ek bölüm mekanizmanın neden çalıştığını ve güvencelerinin nereden geldiğini görmek isteyen okurlar için isteğe bağlı bir okumadır. Asıl yükü üç temel sonuç taşır: eğrilik üzerindeki bir sınırı :numref:`sec_gd` içinde aktarılan güvenli adım büyüklüğü kuralına dönüştüren iniş lemması; Jacobi matrislerinin çarpımı biçiminde yazıldığında kayıptan geriye doğru çarpılarak geri yayılımı (:numref:`sec_backprop`) çok daha ucuza veren zincir kuralı; ve genellik ile varyans arasında ödünleşim kuran, bir beklentinin gradyanına yönelik birbirini tamamlayan iki tahmin edici.

<!--en:5d924947-->
Bu bölüm üç kısımda ilerler. Önce güvenli adım büyüklüklerini sınırlayabilmek ve bir minimumu eyer noktasından ayırt edebilmek için önce tek değişkende (:numref:`sec_mdl-single_variable_calculus`), ardından çok değişkende (:numref:`sec_mdl-multivariable_calculus`) bir fonksiyonun doğrusal ve karesel yaklaşıklamalarını kurarız. Sonra zincir kuralını bir hesaplama çizgesindeki yollar üzerinden toplamdan (:numref:`sec_mdl-chain-rule-graphs`) katman Jacobi matrislerinin çarpımlarına (:numref:`sec_mdl-matrix-calculus`) ve nihayet bunları otomatik olarak çarpan algoritmalara (:numref:`sec_mdl-matrix-calculus-autodiff`) kadar izleriz. Kapanış kısmı ise integral hesabını tanıtır (:numref:`sec_mdl-integral_calculus`) ve beklentilerin gradyanlarını tahmin etmek üzere örnekleme ile türev almayı bir araya getirir (:numref:`sec_mdl-expectation-gradients`).

<!--en:7d2d7fbb-->
Giriş düzeyinde kalkülüse zaten hâkimseniz bazı bölümlerin başındaki ısınma sayfalarını hızlıca gözden geçirebilirsiniz. Gradyanın ötesindeki vektör analizini (ıraksama ve Stokes teoremi gibi) ve ölçü kuramını kapsam dışı bırakıyoruz; diferansiyel denklemler için :numref:`chap_mdl-dynamics` kaynağına bakabilirsiniz.

<!--en:fe9487c3-->
Kalkülüs ve Otomatik Türev Alma: Yerel Modellerden Geri Yayılıma<br>**Taylor yaklaşıklamaları · iniş lemması · gradyanlar ve Hesse matrisleri · hesaplama çizgeleri · matris kalkülüsü · otomatik türev alma · beklenti gradyanları**

<!--en:e98fefaa-->
::: {.slide title="Her Eğitim Adımının Ardındaki İki Temel Soru"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:138c191a-->
- **1. Yerel bir eğime ne kadar uzağa dek güvenilebilir?** $\nabla\ell(\mathbf{w})$ gradyanı birinci mertebeden doğrusal bir modeldir; eğriliğin kaybı bu modelden ne kadar hızlı saptırdığı hangi $\eta$ öğrenme oranlarının güvenli olduğunu belirler.

<!--en:5a2f8c69-->
- **2. $10^8$ ağırlığın gradyanı neden bu kadar ucuzdur?** $10^8$ ağırlığı tek tek oynatmak ~12 gün sürerdi; oysa tek bir geri geçiş $10^8$ tam kısmi türevin tamamını ~30 ms içinde döndürür.

<!--en:8b9709e9-->
::: {.slide title="Derin Öğrenme Kalkülüsünü Taşıyan Üç Temel Direk"}

<!--en:445a79e0-->
[Birleştirici İlkeler]{.kicker}

<!--en:0896dab4-->
- **1. temel direk: iniş lemması (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}):** Taylor açılımının Lagrange kalan terimi, $|f''| \le L$ eğrilik sınırını $0 < \eta < 2/L$ ($\eta^\star = 1/L$) güvenli adım büyüklüklerine dönüştürür.

<!--en:809fe1e1-->
- **2. temel direk: ters kip Jacobi çarpımları (§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}):** $((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1})\cdots\mathbf{J}_1$ çarpımını çıktıdan geriye doğru gruplamak tüm gradyanları $O(1)$ taramada hesaplar.

<!--en:3893726c-->
- **3. temel direk: beklentilerin türevini alma (§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}):** Skor fonksiyonu (REINFORCE) ile yol boyunca yeniden parametrelendirme, genellik ile Monte Carlo varyansı arasında ödünleşim kurar.

<!--en:45784cea-->
::: {.slide title="§{num:chap_mdl-calculus} Yol Haritası: 1B Kesitlerden Örneklemeye"}

<!--en:b514d0e1-->
[Mimari İlerleyiş]{.kicker}

<!--en:e8b513fb-->
- **Kısım I: yerel modeller (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}):** Taylor polinomları, Lagrange kalanları, iniş lemması, düzey kümelerine dik $\nabla f \perp$ gradyanlar ve simetrik $\mathbf{H}_f$ Hesse matrisleri.

<!--en:acfcff02-->
- **Kısım II: zincir kuralı ve otomatik türev alma (§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}):** DAG üzerinde yol toplamları, $df = \langle \nabla f, d\mathbf{X}\rangle$ diferansiyel yöntemi, ikili sayılar, Wengert şeridi, $2\sqrt{T}$ kontrol noktalama, HVP hesapları ve örtük türev alma.

<!--en:dafbee57-->
- **Kısım III: integraller ve beklentiler (§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}):** Riemann toplamları, kalkülüsün temel teoremi, Fubini, akışlarda $|\det\mathbf{J}_{\boldsymbol{\phi}}|$, Leibniz kuralı, REINFORCE ve yol boyunca gradyanlar.

<!--en:742191d0-->
::: {.slide title="Her Bölümü Somutlaştıran Ortak Örnekler"}

<!--en:a077b1cf-->
[Somut Pedagojik Omurga]{.kicker}

<!--en:7f1efce0-->
- **Yerel ve matris modelleri (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-matrix-calculus}):** Lojistik kayıp $\ell(w) = \log(1+e^{-w})$ ($L = 1/4$), $(0, \log 2)$ noktasında log-sum-exp ($\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$), 4 girdili tam sayılı DAG ($\bar{w} = 73{,}472$) ve 2-2-1 ReLU MLP.

<!--en:d70237ab-->
- **Otomatik türev alma ve stokastik kalkülüs (§§{sec_mdl-matrix-calculus-autodiff}–§{num:sec_mdl-expectation-gradients}):** Sıfırdan `Dual`/`Var` motorları ($802$ ile $80{,}200$ işlem karşılaştırması), kutupsal Gauss integrali $\sqrt{2\pi}$ ve $\mathbb{E}[X^2]$ varyansı ($\sigma = 2.0$ ile $7.18$ karşılaştırması).

<!--en:c74ef8f3-->
::: {.slide title="§{num:chap_mdl-calculus} Okuma Rehberi"}

<!--en:123f19cf-->
[Çalışma Rehberi]{.kicker}

<!--en:8c69f975-->
- **Giriş düzeyinde kalkülüs biliyorsanız:** §{sec_mdl-single_variable_calculus} içindeki türev tablosunu ve §{sec_mdl-integral_calculus} içindeki Riemann toplamı / ters türev tekrarını hızlıca geçip doğrudan **ortalama değer teoremi, Lagrange kalanı ve iniş lemması** (§{sec_mdl-single_variable_calculus}) ile **$\mathbb{R}^n$ uzayında değişken değiştirme** (§{sec_mdl-integral_calculus}) konularına atlayın.

<!--en:deb5217b-->
- **Derin öğrenme kuramı ve türetimler için vazgeçilmez:** §{sec_mdl-matrix-calculus} içindeki $df = \langle \nabla f, d\mathbf{X}\rangle$ **diferansiyel yöntemine** ve iz kaydırma kuralına hâkim olun; bu yöntem yüzlerce satırlık matris türevi tablolarının yerini alır ve kare matrislerdeki sessiz devrik hatalarını önler.

<!--en:8f5ffabd-->
- **Sistemler ve modern makine öğrenmesi için vazgeçilmez:** Ters kipin neden ~3 ileri geçiş maliyetinde olduğunu, aktivasyon kontrol noktalamanın belleği $O(T)$ düzeyinden $2\sqrt{T}$ düzeyine nasıl indirdiğini ve ters-üzeri-ileri kipin 4 TB boyutunda bir Hesse matrisi kurmadan $\mathbf{H}\mathbf{v}$ çarpımını nasıl hesapladığını öğrenmek için **§{sec_mdl-matrix-calculus-autodiff} (Otomatik Türev Alma)** konusunu; Monte Carlo gradyan varyansı içinse **§{sec_mdl-expectation-gradients}** konusunu inceleyin.

<!--en:e680ad79-->
**Sıradaki konu (§{sec_mdl-single_variable_calculus} Tek Değişkenli Kalkülüs):** Birinci ve ikinci türevlerin yerel doğrusal ve karesel modelleri nasıl kurduğu, yaklaşıklama hatasını nasıl sınırladığı ve gradyan inişi için güvenli adım büyüklüklerini nasıl belgelediği.

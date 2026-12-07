<!--en:ed404131-->
# Koşullu Üretim

<!--en:e739237a-->
:numref:`sec_basic_gan` ve :numref:`sec_dcgan` içindeki üreticiler *koşulsuzdur*: istenen bir sınıfı, metin istemini veya girdi görüntüsünü belirtmenin hiçbir yolu olmaksızın doğrudan $p(x)$ marjinal veri dağılımından rastgele örnekler çekerler. Özgün GAN makalesinden kısa bir süre sonra :citet:`Mirza.Osindero.2014`, hem $G(z, c)$ üreticisine hem de $D(x, c)$ ayırt edicisine bir $c$ koşullama değişkeni besleyerek *koşullu GAN'ları* (cGAN) tanıttı.

<!--en:2b358c20-->
Bu bölümde üç soruyu ele alıyoruz:

<!--en:1b4716f0-->
1. Koşullu formülasyon hangi amacı optimize eder ve en uygun eleştirmeni neyi tahmin eder?

<!--en:2485cd2c-->
2. $c$ koşullama değişkeni üretici ve ayırt edici mimarilerine nasıl dahil edilmelidir?

<!--en:6a67092f-->
3. Koşullu bir üreticiyi koşul uyumu, örnek sadakati ve sınıf içi çeşitlilik bakımından ayrı ayrı nasıl değerlendiririz?

<!--en:b3c7601a-->
Bu kavramları CIFAR-10 veri kümesinin 10 sınıfı üzerinde sınıfa koşullu bir üretici eğitip değerlendirerek örneklendiriyoruz.

<!--en:0ce06c5c-->
## Koşullu Amaç

<!--en:4f64c329-->
### En Uygun Koşullu Eleştirmen

<!--en:54935a72-->
$c$ ayrık bir sınıf etiketi, bir metin gömmesi veya bir görüntü olabilmek üzere $(x, c) \sim p(x, c)$ veri-koşul çiftleri ortak veri dağılımından çekilsin. $p(c)$ koşul marjinaliyle eşleşmek için gerçek veriden $c \sim p(c)$ örnekliyor ve $x' = G(z, c) \sim q(\cdot \mid c)$ üreterek $q(x, c) = p(c)\,q(x \mid c)$ üretilmiş bileşik dağılımını oluşturuyoruz. Koşullu log-kayıp amacı, klasik ikili log-kayıp formülasyonunu (:numref:`sec_basic_gan`) $(x, c)$ çiftlerine uygular:

<!--en:20a56e03-->
$D(x, c)$ üzerindeki noktasal optimizasyon $\mathcal{X} \times \mathcal{C}$ çarpım uzayı üzerindeki koşulsuz türetimle özdeş olduğundan, en uygun koşullu eleştirmen bileşik yoğunlukların log-oranıdır ve paylaşılan $p(c)$ marjinali bu oranda sadeleşir:

<!--en:f356be1b-->
Böylece her $c$ koşulu için en uygun eleştirmen $p(\cdot \mid c)$ ile $q(\cdot \mid c)$ koşullu dağılımları arasındaki log-yoğunluk oranını hesaplar. $D^\star(x, c)$ ifadesini yeniden :eqref:`eq_gan_cond_V` içinde yerine koymak beklenen koşullu Jensen-Shannon ıraksamasını verir:

<!--en:c0b2e78e-->
Bu ifade küresel minimumu olan $-2\log 2$ değerine ancak ve ancak $p(c) > 0$ olan her $c$ koşulu için $q(\cdot \mid c) = p(\cdot \mid c)$ sağlandığında ulaşır.

<!--en:6c81ef3a-->
### Koşullu Eşleştirme ve Marjinal Eşleştirme

<!--en:79313072-->
Her $q(\cdot \mid c) = p(\cdot \mid c)$ koşullu dilimini eşleştirmek, $q(x) = p(x)$ marjinal görüntü dağılımını eşleştirmekten kesin olarak daha güçlüdür. Örneğin bir CIFAR-10 üreticisinin gerçekçi görüntüler ürettiğini ama tüm sınıf etiketlerini döngüsel olarak kaydırdığını ($q(\cdot \mid c) = p(\cdot \mid c + 1)$) varsayalım. 10 sınıfın tümü eşit $p(c) = 1/10$ önsel olasılığına sahip olduğundan üreticinin $q(x)$ marjinal görüntü dağılımı $p(x)$ ile bire bir eşleşir ve en küçük koşulsuz $\mathrm{JS}(p(x), q(x)) = 0$ ıraksamasına ulaşır. Buna karşılık :eqref:`eq_gan_cond_value` koşullu amacında her dilim yanlış eşleşmiş bir sınıfa karşı karşılaştırılır ($\mathrm{JS}(p(\cdot \mid c), p(\cdot \mid c+1)) \approx \log 2$) ve maksimuma yakın bir koşullu ıraksama doğar (Alıştırma :exref:`ex_conditional-verify-decomposition-eqref-eq`).

<!--en:8e6a9bfe-->
Tersine, :eqref:`eq_gan_cond_value` içinde her $c$ koşulunun kendi $p(c)$ önsel sıklığıyla ağırlıklandırıldığına dikkat edin: $p(c) = \epsilon$ olasılıklı nadir bir koşul amaca en çok $2\epsilon \log 2$ katkıda bulunur; bu yüzden dengesiz veri kümeleri üreticinin nadir sınıfları görmezden gelmesini önlemek için çoğunlukla sınıf dengeli örnekleme gerektirir.

<!--en:e71cd5ff-->
## Koşullama Mimarileri

<!--en:b4a755be-->
### Üç Koşullama Mekanizması

<!--en:1489fc3c-->
:numref:`fig_gan_conditioning`, bir $c$ koşulunu üreticiye veya ayırt ediciye beslemenin üç temel yolunu gösterir:

<!--en:2cac0d6b-->
1. *Birleştirme* (:cite:`Mirza.Osindero.2014`), $c$ koşulunu bir $e_c$ vektörüne gömer ve onu $z$ gizil vektörüyle birleştirir (ya da uzamsal öznitelik haritalarına yayıp onlarla birleştirir).

<!--en:f9729191-->
2. *Öznitelik modülasyonu*, bir ara $h$ öznitelik haritasının her kanalını $c$ koşulunun öğrenilmiş fonksiyonlarıyla ölçekler ve kaydırır: $a(c) \odot h + b(c)$. $h$ önce normalleştirildiğinde bu yöntem *koşullu yığın normalleştirmesi* (:cite:`De-Vries.Strub.Mary.ea.2017,Brock.Donahue.Simonyan.2019`) (veya AdaIN / FiLM) adını alır ve koşulu üreticinin her çözünürlüğüne enjekte eder.

<!--en:6a3fc184-->
3. *İzdüşümlü ayırt edici başlığı* (:cite:`Miyato.Koyama.2018`), bir $e_c$ sınıf gömmesi ile ayırt edicinin ortaklanmış $\phi(x)$ öznitelik vektörünün iç çarpımını alır ve üzerine koşulsuz bir $\psi_0(x)$ puanı ekler.

<!--en:bd62b65d-->
![GAN'lar için üç koşullama mekanizması. Solda: birleştirme, girdiye veya öznitelik haritasına bir $e_c$ gömmesi ekler. Ortada: öznitelik modülasyonu koşula bağlı kanal bazlı $a(c) \odot h + b(c)$ ölçekleme ve kaydırmasını uygular. Sağda: izdüşümlü ayırt edici başlığı $e_c^\top \phi(x) + \psi_0(x)$ değerini hesaplar.](../img/mdl-gan-conditioning.svg)

<!--en:fb0a902f-->
Aşağıda sınıf başına ölçek ve kaydırma gömme tabloları $a(c) = 1$ ve $b(c) = 0$ (birim gönderim) olarak ilklenen `Modulate` katmanını gerçekleştiriyor ve sınıf 3 üzerindeki bir gradyan adımının gömme tablolarında yalnızca 3. satırı güncellediğini doğruluyoruz.

<!--en:2a668a57-->
Katmanı çalıştırmadan önce iki şeyi öngörebiliriz. İlklemede sınıf ne olursa olsun çıktı girdiye eşit olmalıdır. Ayrıca yalnızca sınıf 3'ü (aşağıda kullanılan CIFAR-10 sırasına göre kedi) isteyen bir yığın üzerindeki gradyan adımı her tabloda yalnızca 3. satırı değiştirmeli, diğer hiçbir satıra dokunmamalıdır; çünkü bir gömme araması gradyanı yalnızca okuduğu satırlara geçirir. Doğrulama testi $2h + 1$ oyuncak hedefine doğru böyle tek bir adım atar.

<!--en:d4edd026-->
### Bayes Kuralı ile İzdüşüm Başlığının Türetilmesi

<!--en:d143b536-->
Paylaşılan $p(c)$ önseliyle :eqref:`eq_gan_cond_dstar` ifadesinin pay ve paydasına $p(x \mid c) = p(c \mid x)p(x)/p(c)$ Bayes kuralını uygulamak, en uygun koşullu eleştirmeni iki terime ayırır:

<!--en:aaed50b8-->
İlk terim *sınıf uyumunu* ($x$ noktasında gerçek ve üretilmiş sınıf sonsallarının log-oranını), ikinci terim ise *koşulsuz örnek gerçekçiliğini* ölçer. Her iki sınıf sonsalını da paylaşılan bir $\phi(x)$ öznitelik gösterimi üzerinde softmax sınıflandırıcıları olarak, yani $p(c \mid x) \propto \exp(u_c^\top \phi(x))$ ve $q(c \mid x) \propto \exp(w_c^\top \phi(x))$ biçiminde modellersek log-oranları $(u_c - w_c)^\top \phi(x)$ artı $c$ sınıfından bağımsız bir log-bölüşüm farkı olur. Log-bölüşüm farkını ve $\log(p(x)/q(x))$ terimini tek bir skalar $\psi_0(x)$ başlığında toplamak ve $e_c = u_c - w_c$ tanımlamak :citet:`Miyato.Koyama.2018` tarafından önerilen *izdüşümlü ayırt ediciyi* verir (Alıştırma :exref:`ex_conditional-projection-derivation-modeled-both`; Alıştırma :exref:`ex_conditional-auxiliary-classifier-bias` içindeki yardımcı sınıflandırıcılı GAN ile karşılaştırın):

<!--en:c8f97d50-->
## CIFAR-10 Üzerinde Sınıfa Koşullu Üretim

<!--en:5170f39f-->
Şimdi CIFAR-10 veri kümesinin (`d2l.load_cifar10_arrays` ile yüklenen, sınıf başına 5000 adet olmak üzere) 50 000 etiketli $32 \times 32$ eğitim görüntüsü üzerinde sınıfa koşullu bir üretici eğitiyoruz.

<!--en:51e47f10-->
### Koşullu Üretici ve İzdüşümlü Eleştirmen

<!--en:07c14769-->
$32 \times 32$ çözünürlükte `d2l.Generator` ve `d2l.Discriminator` (:numref:`sec_dcgan`) sınıflarını genişletiyoruz:

<!--en:f811f55b-->
- `CondGenerator`, $4 \times 4 \times 64$ boyutuna yayılmış 64 boyutlu birim varyanslı bir sınıf gömmesini üreticinin `extra` girdi yuvasına geçirir (Alıştırma :exref:`ex_conditional-modulated-generator` bu girdi birleştirmesini blok başına `Modulate` katmanlarıyla karşılaştırır).

<!--en:6221a3fa-->
- `ProjectionCritic`, $\phi(x)$ vektörünü elde etmek için $4 \times 4$ boyutlu `self.phi(x)` öznitelik haritasını uzamsal olarak toplar ve eleştirmenin koşulsuz bir ayırt edici olarak başlaması için $e_c = 0$ ilklemesiyle $e_c^\top \phi(x) + \psi_0(\phi(x))$ (:eqref:`eq_gan_cond_projection`) ifadesini hesaplar.

<!--en:6a749dc1-->
`nnx.Embed` katmanının varsayılan ilklemesi elemanları gömme genişliğinin karekökünün tersi olan standart sapmayla (burada sekizde bir) çeker; bu yüzden kod açıkça birim varyans ister.

<!--en:a72af257-->
`ProjectionCritic`, :eqref:`eq_gan_cond_projection` bağıntısını gerçekleştirir. Taban sınıfın `phi` metodu karıştırma evrişiminden sonraki $4 \times 4$ öznitelik haritasını döndürür; bunu konumlar üzerinden toplamak $\phi(x)$ vektörünü verir. $\phi(x)$ üzerindeki doğrusal bir başlık $\psi_0(x)$ terimini verir ve düzleştirilmiş haritayı okuyan taban başlığının yerini alır; bir tablo da sınıf başına bir $e_c$ gömmesi tutar. Tablo sıfırdan başladığı için eleştirmen koşulsuz bir eleştirmen olarak başlar ve etiket terimini veriden öğrenir.

<!--en:9d02a473-->
### Aynı Sınıf Çiftleriyle Eğitim

<!--en:5d6ec6c9-->
Yığın boyutu 128 ve gradyan cezası ağırlığı $\gamma = 0.5$ kullanarak `d2l.train_r3gan` (:numref:`sec_dcgan`) ile 15 000 adım boyunca eğitim yapıyoruz. Her mini yığında üretilen görüntüler gerçek mini yığının tam $y$ sınıf etiketlerine koşullandırılır; böylece $\log \sigma(D(x, c) - D(x', c))$ göreceli eşleştirme kaybı her zaman *aynı* $c$ sınıfından gerçek bir görüntü ile üretilmiş bir görüntüyü karşılaştırır. Karşılaştırmalar yalnızca sınıf içinde yapıldığından $D(x, c)$ puanının sınıf başına bağımsız bir $\zeta_c$ toplamsal sabitine kadar kayma değişmezi olduğuna dikkat edin (Alıştırma :exref:`ex_conditional-critic-classifier`); ayrılmış 512 test çifti üzerinde kaydedilen $\hat P(D(x, c) > D(x', c))$ ikili sıralama doğruluğu sınıf bazlı bu kaymalara karşı değişmezdir.

<!--en:d32ff5a8-->
Kayıtların ortalamasını son 5000 adım üzerinden, çift doğruluğunun ortalamasını ise ayrıca ilk 2000 adım üzerinden alıyoruz.

<!--en:27fd4e53-->
15 000 adımın tamamı boyunca `loss_D`, `loss_G` ve ayrılmış `accuracy` yörüngelerini çizmek, izdüşümlü eleştirmen ile koşullu üreticinin ne kadar hızlı kararlı bir oyuna yerleştiğini gösterir:

<!--en:4d181d02-->
Başlangıçtaki geçiş evresinin ardından eleştirmenin eşleştirme kaybı $0.52$ yakınında ($\log 2 \approx 0.69$ altında) kararlılaşır ve ayrılmış aynı sınıf çifti sıralama doğruluğu $0.80$ civarına yerleşir.

<!--en:99eed541-->
### Sınıfa Koşullu Örnekler

<!--en:04f38785-->
Aşağıda `ema_G` modelinden 10 CIFAR-10 sınıfının her biri için 9 örnek üretiyoruz.

<!--en:48639466-->
Her $3 \times 3$ panel, 9 gizil çekiliş boyunca duruşu ve rengi çeşitlendirirken istenen sınıfın görsel özelliklerini yansıtır (örneğin uçaklar ve gemiler için mavi gökyüzü ve su, kurbağalar ve geyikler için yeşil yapraklar, otomobiller ve kamyonlar için yol arka planları).

<!--en:cb526ed2-->
## Koşullu Üreticinin Değerlendirilmesi

<!--en:64c5d380-->
Koşullu bir üretici birbirinden ayrı üç eksende başarısız olabilir:

<!--en:7056caee-->
1. *Yanlış sınıf* (zayıf koşul uyumu),

<!--en:d2f76664-->
2. *Gerçekçi olmayan görüntüler* (zayıf örnek sadakati) veya

<!--en:f6058389-->
3. *Sınıf içi çeşitlilik eksikliği* (her sınıf içinde mod düşmesi).

<!--en:78fb2bb0-->
:numref:`tab_gan_cond_failures` içinde özetlendiği üzere tek bir ölçüt bu üç hata modunun tamamını yakalayamaz. Bu nedenle bir *hakem sınıflandırıcıyı* (sınıf uyumunu ölçer), marjinal öznitelik uzaklıkları (FD ve $\mathrm{MMD}^2$) ve *sınıf bazlı* $K$-NN kesinlik ve duyarlılığıyla birleştiriyoruz.

<!--en:facee8cb-->
:Değerlendirme ölçütlerinin koşullu üretim hata modlarına duyarlılığı.

<!--en:d36f18a9-->
| hata modu | sınıf uyumu | marjinal FD, $\mathrm{MMD}^2$ | sınıf bazlı kesinlik | sınıf bazlı duyarlılık |

<!--en:230c9e5b-->
| yanlış sınıf | yakalar | kör | yakalar | yakalar |

<!--en:1c44a041-->
| zayıf görüntü sadakati | kısmi | yakalar | yakalar | kısmi |

<!--en:a8524791-->
| düşük sınıf içi çeşitlilik | kör (ödüllendirebilir) | yakalar | kör (ödüllendirebilir) | yakalar |

<!--en:bab203cd-->
### Hakem Sınıflandırıcı ve Sınıf Uyumu

<!--en:1eb61772-->
3 bloklu CIFAR-10 sınıflandırıcısı `d2l.FeatureCNN` (:numref:`sec_dcgan`) ağını bağımsız hakemimiz olarak 15 dönem boyunca eğitiyor ($\sim 78\%$ test doğruluğuna ulaşır) ve hem sınıf tahminlerini hem de sondan bir önceki 128 boyutlu öznitelik katmanını kullanıyoruz.

<!--en:917af285-->
`ema_G` modelinden sınıf başına 500 görüntü üretiyor ve hakemin üretilmiş görüntüler üzerindeki sınıflandırma doğruluğunu (uyum), her sınıfın gerçek test görüntüleri üzerindeki doğruluğuyla karşılaştırıyoruz.

<!--en:20f4dc22-->
10 sınıfın her biri için `align` değerini hakemin gerçek test görüntülerindeki `cls_acc` doğruluğunun yanına tablolaştırmak, `ema_G` üreticisinin istenen sınıf etiketine ne ölçüde uyduğunu gösterir:

<!--en:7c9f67de-->
10 sınıf üzerindeki ortalama sınıf uyumu $0.72\text{--}0.74$ düzeyindedir ve hakemin gerçek CIFAR-10 test görüntülerindeki doğruluğunun ($0.78$) yalnızca $4\text{--}6$ yüzde puanı altındadır.

<!--en:3ae56a00-->
### Sadakat ve Sınıf İçi Çeşitlilik

<!--en:d855dd35-->
Ardından sınıf başına 1000 test görüntüsünü 500 görüntülük bir referans kümesi (`f_real`) ve 500 görüntülük bir gerçek taban kümesine (`f_real2`) bölüyor; marjinal FD ve $\mathrm{MMD}^2$ (`d2l.fid_score`, `d2l.kid_score`) ile birlikte sınıf bazlı $K$-NN kesinlik ve duyarlılığını ($K = 3$ ile `d2l.precision_recall`) hesaplıyoruz.

<!--en:985d3d63-->
Şimdi gerçek test tabanı `f_real2` ve üretilen her iki çekiliş (`f_gen`, `f_gen2`) için `f_real` referans kümesine karşı marjinal öznitelik uzaklığını (`d2l.fid_score`) ve karesel MMD değerini (`d2l.kid_score`) karşılaştırıyor, ayrıca aralık dışına taşan ham piksel değerlerinin `out_of_range` oranını kontrol ediyoruz:

<!--en:08ac7b78-->
FD ölçütünde üretilmiş küme referanstan tabanın durduğunun on ile on iki katı uzağa düşer ve ikinci çekiliş FD değerini onda birden az oynatır; dolayısıyla uzaklık çekilişe değil üreticiye aittir. $\mathrm{MMD}^2$ ölçütünde taban kendi gürültüsü içinde sıfırda, üretilmiş küme ise yaklaşık 0.11 değerinde oturur. Kırpma öncesinde yaklaşık yüz ham değerden biri $[-1, 1]$ aralığının dışına düşer; dolayısıyla kırpma çok az pikseli değiştirir ve pek az şeyi gizler.

<!--en:fc910fb2-->
Uzaklıklar tüm farkları tek bir sayıya katlar. Sınıf bazlı kesinlik ve duyarlılık iki tür farkı birbirinden ayırır: kendi sınıfındaki hiçbir gerçek görüntüye benzemeyen üretilmiş görüntüler ve hiçbir üretilmiş görüntüye benzemeyen gerçek görüntüler. Her öznitelik vektörünün etrafına kendi kümesindeki üçüncü en yakın komşusuna kadar uzanan bir yuvar çizin (:numref:`subsec_gan_precision_recall`). *Kesinlik*, $c$ sınıfından üretilmiş görüntülerin $c$ sınıfındaki bir gerçek yuvarın içine düşen oranıdır; *duyarlılık* ise $c$ sınıfındaki gerçek görüntülerin bir üretilmiş yuvarın içine düşen oranıdır. Hücre referansa karşı her sınıf için ikisini de hesaplar, sınıflar üzerinden ortalamalarını ve en kötü sınıfı yazdırır ve öznitelikler ile sınıflar üzerinden ortalaması alınmış sınıf içi öznitelik varyansıyla sona erer.

<!--en:7d35c04e-->
Sınıf bazlı kesinlik üretilmiş görüntülerde ($0.90$) gerçek tabandan ($0.85$) bile *daha yüksektir*; bu durum üretilen özniteliklerin gerçek sınıf kümelerinin iyice içine düştüğünü gösterir. Buna karşılık sınıf bazlı duyarlılık önemli ölçüde daha düşüktür ($0.83$ karşısında $0.58$; beraberinde ~%20 daha düşük sınıf içi öznitelik varyansıyla gelir) ve üreticinin sınıfların tüm çeşitliliğini kapsamak yerine her sınıfın modlarının yakınında yoğunlaştığını ortaya koyar.

<!--en:5d356e2d-->
### Kütle Merkezi Prototip Dayanak Çizgisi

<!--en:7f22bbd9-->
Yüksek uyum ve yüksek kesinliğin çeşitlilik eksikliğini nasıl maskeleyebildiğini görmek için, her sınıfta öznitelikleri kendi sınıf kütle merkezine en yakın olan 100 gerçek taban görüntüsünü seçerek bir *prototip dayanak çizgisi* oluşturuyor ve bunları sınıf başına 100 rastgele gerçek taban görüntüsü ve 100 üretilmiş görüntüyle karşılaştırıyoruz.

<!--en:230c5340-->
:numref:`tab_gan_cond_failures` içinde öngörüldüğü gibi kütle merkezine en yakın prototipler kusursuza yakın uyum (rastgele gerçek görüntülerden bile yüksek, yaklaşık $0.9$) ve kesinlik (yaklaşık $0.97$) elde eder; ancak öznitelik kovaryansları yapay olarak büzüldüğü için ağır biçimde bozulmuş duyarlılıktan (yaklaşık $0.85$ karşısında $0.4$ altı) ve çok daha kötü FD değerinden ($0.43$ karşısında yaklaşık $3$) muzdariptir. BigGAN'ın *budama hilesi*, $z$ gizil dağılımını sıfıra doğru budayarak duyarlılığı bilinçli biçimde daha yüksek kesinlik ve uyumla takas eder (Alıştırma :exref:`ex_conditional-biggan-s-truncation-trick`).

<!--en:30ac03ff-->
## Özet

<!--en:52809c78-->
Hem $G(z, c)$ üreticisini hem de $D(x, c)$ eleştirmenini $c \sim p(c)$ üzerine koşullamak, dilim bazlı en uygun $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ eleştirmenini verir ve beklenen koşullu $\mathbb{E}_{c \sim p(c)}[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$ ıraksamasını en küçükler. Bayes kuralını uygulamak $D^\star(x, c)$ puanını bir $\log(p(c \mid x)/q(c \mid x))$ sınıf uyumu terimi ile bir $\log(p(x)/q(x))$ koşulsuz gerçekçilik terimine ayırarak $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$ izdüşümlü ayırt edici başlığını motive eder (:cite:`Miyato.Koyama.2018`). Koşullu bir üreticiyi değerlendirmek koşul uyumunu (bağımsız bir hakem sınıflandırıcı üzerinden), örnek sadakatini (sınıf bazlı kesinlik) ve sınıf içi çeşitliliği (sınıf bazlı duyarlılık ve öznitelik uzaklıkları) birbirinden ayırmayı gerektirir. Duyarlılık ölçütü olmadan, yalnızca kurallı sınıf prototipleri yayan bir üretici sınıf içi çeşitliliği çökertirken yüksek sınıflandırıcı uyumu ve yüksek kesinlik elde edebilir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:db791930-->
1. [code] **Yoğunlukları bilinen iki Gauss dilimi.** $p(\cdot \mid 1) = \mathcal{N}(-2, 1)$ ve $p(\cdot \mid 2) = \mathcal{N}(2, 1)$ olmak üzere $c \in \{1, 2\}$ eşit olasılıklı olsun; $q(\cdot \mid 1) = \mathcal{N}(0, 1)$ iken $q(\cdot \mid 2) = \mathcal{N}(2, 1)$ olduğunu varsayalım.
    1. Tek boyutlu sayısal integrasyon ile :eqref:`eq_gan_cond_value` kuramsal değerini hesaplayın.
    1. :eqref:`eq_gan_cond_V` amacını en büyüklemek üzere $(x, \text{one\_hot}(c))$ üzerinde küçük bir MLP eleştirmeni eğitin, yakınsadığı amaç değerinin (a) şıkkıyla eşleştiğini doğrulayın ve her iki dilim için $D(x, c)$ eğrisini :eqref:`eq_gan_cond_dstar` tam log-yoğunluk oranına karşı çizin.
    1. Şimdi üreticinin iki sınıfı birbiriyle değiştirdiğini varsayın: $q(\cdot \mid 1) = \mathcal{N}(2, 1)$ ve $q(\cdot \mid 2) = \mathcal{N}(-2, 1)$. Hem :eqref:`eq_gan_cond_value` koşullu değerini hem de ($c$ bilgisini yok sayarak) marjinal koşulsuz değeri hesaplayın ve eğitim yoluyla doğrulayın.
   :exlabel:`ex_conditional-verify-decomposition-eqref-eq`

<!--en:7d7c767b-->
1. **İzdüşümlü ayırt edici başlığının ifade gücü.** :eqref:`eq_gan_cond_projection` türetimi hem $p(c \mid x)$ hem de $q(c \mid x)$ için paylaşılan bir $\phi(x)$ öznitelik haritası varsaymıştı.
    1. $p(c \mid x) \propto \exp(u_c^\top \phi_p(x))$ ve $q(c \mid x) \propto \exp(w_c^\top \phi_q(x))$ ayrı öznitelik haritaları kullanıyorsa, ortaya çıkan en uygun eleştirmenin birleştirilmiş $(\phi_p(x), \phi_q(x))$ öznitelik vektörü üzerinde hâlâ :eqref:`eq_gan_cond_projection` izdüşüm biçimine sahip olduğunu gösterin.
    1. Ayrık $K$ sınıf için $\dim(\phi(x)) \geq K$ olduğu sürece *herhangi* bir $D(x, c)$ fonksiyonunun $e_c^\top \phi(x) + \psi_0(x)$ biçiminde yazılabileceğini gösterin.
   :exlabel:`ex_conditional-projection-derivation-modeled-both`

<!--en:ef429280-->
1. [short-code] **İzdüşümlü eleştirmeni sınıflandırıcı olarak kullanmak.** Eğitilmiş izdüşümlü eleştirmen `net_D`, her $x_i$ görüntüsüne on adet $S_{ic} = D(x_i, c)$ puanı atar.
    1. $D^\star(x, c) - D^\star(x, c')$ farkını $p(c \mid x)$ ve $q(c \mid x)$ cinsinden ifade etmek için :eqref:`eq_gan_cond_bayes` bağıntısını kullanın. $\arg\max_c D^\star(x, c)$ seçimi neden $\arg\max_c p(c \mid x)$ Bayes sınıflandırıcısından farklıdır?
    1. Aynı sınıf eşleştirmesi $D(x, c)$ içinde sınıf bazlı keyfi bir $\zeta_c$ kayması bıraktığından, $\hat\zeta_c$ değerini $c$ sınıfının üretilmiş görüntülerindeki ortalama eleştirmen puanı olarak tahmin edin ve `test_X` üzerinde ham $\arg\max_c S_{ic}$ ile kayması düzeltilmiş $\arg\max_c (S_{ic} - \hat\zeta_c)$ sınıflandırma doğruluğunu karşılaştırın.
    1. $q(\cdot \mid c) \to p(\cdot \mid c)$ iken kayması düzeltilmiş eleştirmen doğruluğu neden rastgele tahmine ($1/10$) yaklaşmak zorundadır?
   :exlabel:`ex_conditional-critic-classifier`

<!--en:26eefb5b-->
1. [code] **Modülasyonlu üretici ile girdi birleştirmesi.** ● Sınıf bilgisinin girdi birleştirmesi yerine her evrişim bloğundan sonra bir `Modulate` katmanıyla girdiği koşullu bir üretici kurun.
    1. İlklemede ($a(c) = 1, b(c) = 0$) modülasyonlu üreticinin çıktısı $c$ sınıfından bağımsızdır. İlk üretici adımında izdüşümlü eleştirmenden $a(c)$ ve $b(c)$ parametrelerine göre sıfırdan farklı gradyanların nasıl doğduğunu izleyin.
    1. Hem modülasyonlu üreticiyi hem de `CondGenerator` modelini her biri iki tohum üzerinden 4000 adım boyunca eğitin; ortalama sınıf uyumu ve sınıf bazlı duyarlılıklarını karşılaştırın.
   :exlabel:`ex_conditional-modulated-generator`

<!--en:a6b90c4f-->
1. [code] **Budama hilesi ve kesinlik-duyarlılık ödünleşimi.** Budama hilesi (:cite:`Brock.Donahue.Simonyan.2019`), her gizil koordinatı $[-\tau, \tau]$ aralığına budanmış standart normal dağılımdan örnekler.
    1. 100 boyutlu bir gizil vektör ve $\tau \in \{0.5, 1, 2\}$ için budanmış örnekleme altında beklenen karesel norm olan $\mathbb{E}[\|z\|^2]$ değerini hesaplayın ve eğitim sırasındaki $\mathbb{E}[\|z\|^2] = 100$ değeriyle karşılaştırın.
    1. $\tau \in \{0.5, 1, 2, \infty\}$ için budanmış örnekleme altında `ema_G` modelini değerlendirin; `f_real` karşısında sınıf uyumunu, sınıf bazlı kesinlik ve duyarlılığı ve FD değerini bildirin. $\tau$ değerini düşürmenin duyarlılığı daha yüksek uyum ve kesinlikle takas ederek üreticiyi kütle merkezi prototip rejimine doğru taşıdığını doğrulayın.

   *Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Soru 15.6 kaynağından uyarlanmıştır.*
   :exlabel:`ex_conditional-biggan-s-truncation-trick`

<!--en:42930edb-->
1. **Yardımcı sınıflandırıcılı GAN (AC-GAN) yanlılığı.** ● Bir AC-GAN (:cite:`Odena.Olah.Shlens.2017`), yardımcı bir $C(c \mid x)$ sınıflandırıcısı eğitir ve üretici kaybına $-\mathbb{E}_{c \sim p(c), x \sim q(\cdot \mid c)}[\log C(c \mid x)]$ çapraz entropisini ekler.
    1. Bu yardımcı üretici kaybının şu ifadeye eşit olduğunu gösterin:

       $$\mathbb{E}_{x \sim q}\Big[H\big(q(\cdot \mid x)\big) + D_{\textrm{KL}}\big(q(\cdot \mid x) \,\|\, C(\cdot \mid x)\big)\Big].$$

    1. $C(c \mid x) = p(c \mid x)$ olduğunda ve sınıflar örtüştüğünde ($H(p(\cdot \mid x)) > 0$), bu terimi en küçüklemenin neden üreticiyi veri dağılımının örtüşen bölgelerinden kaçınmaya teşvik ettiğini ve izdüşümlü ayırt ediciye (:eqref:`eq_gan_cond_bayes`) kıyasla sınıf içi çeşitliliği azalttığını açıklayın.
   :exlabel:`ex_conditional-auxiliary-classifier-bias`

<!--en:042792e0-->
[Tartışmalar](https://d2l.discourse.group/t/36813)

<!--en:909a12ea-->
Koşullu Üretim ve İzdüşümlü Ayırt Ediciler<br>**koşullu minimaks oyunu · dilim bazlı JS ıraksaması · öznitelik modülasyonu · Miyato-Koyama izdüşüm başlığı · uyum ve çeşitlilik değerlendirmesi**

<!--en:fb5c23a8-->
::: {.slide title="Koşulsuz GAN'lar Sınıf İsteklerine Neden Uyamaz?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:bfaa8ce0-->
Koşulsuz üreticiler belirli bir $c$ sınıfını (örneğin *"bird"* veya *"ship"*), metin altyazısını ya da kaynak görüntüyü istemek için hiçbir mekanizma olmaksızın doğrudan $p(x)$ marjinal görüntü dağılımından rastgele örnekler çeker:

<!--en:6bf88dcc-->
- **Marjinal eşleşme $\neq$ koşullu uyum:** 10 sınıflı bir CIFAR-10 üreticisinin gerçekçi görüntüler ürettiğini ama her etiketi döngüsel olarak kaydırdığını varsayalım: $q(x \mid c) = p(x \mid c + 1 \bmod 10)$.

<!--en:3611b1b4-->
- $10$ sınıfın tamamı eşit $p(c) = \frac{1}{10}$ önseline sahip olduğundan, her sınıf isteği yanlış nesneyi döndürdüğü halde $q(x) = \sum_c p(c)q(x \mid c) = p(x)$ marjinal dağılımı veriyle **kusursuz** eşleşir ($\mathrm{JS}(p(x), q(x)) = 0$).

<!--en:2cd9bbb1-->
- **Çözüm (Mirza ve Osindero, 2014):** $c$ koşulunu **hem** $G(z, c)$ üreticisine **hem de** $D(x, c)$ ayırt edicisine besleyin.

<!--en:bd9fbf4b-->
::: {.slide title="(x, c) Çiftleri Üzerinde Koşullu Minimaks Oyunu"}

<!--en:9d5e7bff-->
[Formülasyon ve En Uygun Eleştirmen]{.kicker}

<!--en:5bccc0d5-->
- **Ortak gerçek ve üretilmiş çiftler:** Gerçek $(x, c) \sim p(x, c)$ çiftlerini, $c \sim p(c)$ koşulunun gerçek marjinalden çekildiği ve $x' = G(z, c) \sim q(\cdot \mid c)$ olarak üretildiği çiftlerle karşılaştırın.

<!--en:403e39c7-->
- **Paylaşılan $p(c)$ önselinin sadeleşmesi:** $\mathcal{X} \times \mathcal{C}$ üzerindeki noktasal optimizasyon pay ve paydada $p(c)$ çarpanını sadeleştirerek tam dilim bazlı log-yoğunluk oranını geri kazandırır.

<!--en:2e5f5ca0-->
::: {.slide title="Beklenen Koşullu JS Iraksaması ve Nadir Sınıflar"}

<!--en:78372514-->
[Anakütle Değeri ve Sınıf Dengesizliği]{.kicker}

<!--en:f6117c1e-->
- **Her $c$ koşul dilimi için bağımsız oyun:** Küresel minimum olan $-2\log 2$ değerine ancak ve ancak $p(c) > 0$ olan her $c$ için $q(\cdot \mid c) = p(\cdot \mid c)$ olduğunda ulaşır (döngüsel etiket kaymalarını anında yakalar).

<!--en:31399d60-->
- **Nadir sınıf tuzağı:** $c$ dilimi $p(c)$ ile ağırlıklandırıldığından $p(c) = 10^{-3}$ olasılıklı nadir bir sınıf en çok $0.0014$ nat katkıda bulunur; bu durum sınıf dengeli mini yığın örneklemesini motive eder.

<!--en:85134e03-->
::: {.slide title="Koşullama İçin Üç Mimari Mekanizma"}

<!--en:cbef823d-->
[Üretici ve Eleştirmen Koşullaması]{.kicker}

<!--en:7a360cf7-->
1. **Birleştirme (Mirza ve Osindero, 2014):** $c \mapsto e_c$ gömmesini yapın ve $z$ gizil vektörüyle birleştirin ya da uzamsal öznitelik haritalarına yayın (örneğin $4 \times 4 \times d_e$).

<!--en:102e4b8e-->
2. **Öznitelik modülasyonu (Koşullu BatchNorm / AdaIN / FiLM):** Üretici boyunca evrişimlerden sonra koşula bağlı kanal bazlı $a(c) \odot h + b(c)$ ölçekleme ve kaydırmasını uygulayın.

<!--en:d6aed7b0-->
3. **İzdüşümlü ayırt edici başlığı (Miyato ve Koyama, 2018):** Bir $e_c$ sınıf gömmesi ile eleştirmenin ortaklanmış $\phi(x)$ öznitelik vektörü arasında $e_c^\top \phi(x) + \psi_0(x)$ iç çarpımını hesaplayın.

<!--en:f3f7d2da-->
::: {.slide title="Kanal Bazlı Öznitelik Modülasyon Katmanı"}

<!--en:c3a5cd44-->
[Birim İlkleme ve Seyrek Gradyanlar]{.kicker}

<!--en:9f6973f1-->
`Modulate`, $a(c) = \mathbf{1}, b(c) = \mathbf{0}$ birim dönüşümüne ilklenen sınıf bazlı $a(c)$ ölçek ve $b(c)$ kaydırma gömme tablolarını tutar. Gömme araması gradyanları yalnızca mini yığında okunan satırlara geri yaydığından, sınıf $3$ üzerindeki bir adım yalnızca satır $3$ değerlerini günceller:

<!--en:d2f8e103-->
::: {.slide title="Bayes Kuralı ile İzdüşüm Başlığının Türetilmesi"}

<!--en:ce3837d9-->
[Miyato ve Koyama Ayrışımı]{.kicker}

<!--en:9f4a3cb5-->
- **Toplamsal ayrışım:** Bayes kuralı koşullu log-oranı **sınıf uyumu** $\log(p(c \mid x)/q(c \mid x))$ artı **koşulsuz gerçekçilik** $\log(p(x)/q(x))$ toplamına ayırır.

<!--en:4ea7dc66-->
- **İç çarpım başlığı (Miyato ve Koyama, 2018):** $p(c \mid x)$ ve $q(c \mid x)$ dağılımlarını $\phi(x)$ eleştirmen öznitelikleri üzerinde softmax sınıflandırıcıları olarak modellemek, $e_c = u_c - w_c$ sınıf gömmesiyle log-oranlarını $\phi(x)$ cinsinden doğrusal yapar.

<!--en:0d6fb44b-->
::: {.slide title="İzdüşümlü Ayırt Edici ve Yardımcı Sınıflandırıcı"}

<!--en:18c987fe-->
[Neden Düşük Sınıf Entropisi Zorlanmamalıdır?]{.kicker}

<!--en:a9c3c324-->
- **AC-GAN entropi düşürme yanlılığı (Odena vd., 2017):** $H(q(\cdot \mid x'))$ entropisini en küçüklemek, gerçek sınıfların örtüştüğü bölgelere ($H(p(\cdot \mid x)) > 0$) örnek koyduğu için üreticiyi cezalandırır ve sınıf içi çeşitliliği abartılı kurallı prototiplere çökertir.

<!--en:1e6c7fcd-->
- **Yansız izdüşümlü eleştirmen:** Koşullu entropiyi sıfıra zorlamaksızın $q(\cdot \mid c) = p(\cdot \mid c)$ noktasında sıfırlanan $\log(p(c \mid x)/q(c \mid x))$ oranını tahmin eder.

<!--en:3c373d43-->
::: {.slide title="CondGenerator ve ProjectionCritic Gerçekleştirimi"}

<!--en:2dc21d1a-->
[32×32 CIFAR-10 Omurgası]{.kicker}

<!--en:79229161-->
::: {.slide title="CondGenerator ve ProjectionCritic Gerçekleştirimi (Devamı)"}

<!--en:2dc21d1a-2-->
[32×32 CIFAR-10 Omurgası]{.kicker}

<!--en:0ddda4d5-->
Şekil kontrolü: üretici 100 boyutlu gizilleri ve etiketleri $32 \times 32$ RGB görüntülere eşler, eleştirmen ise görüntü başına tek bir puan döndürür:

<!--en:085ecbfa-->
::: {.slide title="CIFAR-10 Üzerinde Aynı Sınıf Göreceli Eşleştirmesi"}

<!--en:0dd06fbe-->
[Eğitim Protokolü ve Kayma Değişmezliği]{.kicker}

<!--en:bc23c4d9-->
`CondGenerator` ve `ProjectionCritic` ağları, $50{,}000$ CIFAR-10 görüntüsü ($32 \times 32$) üzerinde her gerçek görüntü **aynı $c$ sınıfından** üretilmiş bir görüntüyle eşleştirilerek `train_r3gan` (yığın boyutu $128$, $\gamma = 0.5$) ile $15{,}000$ adım boyunca eğitilir:

<!--en:2d66ed17-->
- **Aynı sınıf eşleştirme kaybı:** $-\mathbb{E}_{c}[\log \sigma(D(x, c) - D(x', c))]$ ifadesi $0.52$ yakınında ($\log 2 \approx 0.69$ altında) kararlılaşır; ayrılmış aynı sınıf sıralama doğruluğu ise $0.80$ civarına yerleşir.

<!--en:a8e9e47a-->
- **Sınıf bazlı kayma değişmezliği:** Karşılaştırmalar yalnızca her $c$ sınıfının kendi içinde gerçekleştiğinden, $D(x, c) \mapsto D(x, c) + \zeta_c$ puanını sınıfa bağlı keyfi bir $\zeta_c$ sabiti kadar kaydırmak eşleştirme kaybını değiştirmez.

<!--en:8ac61b3d-->
::: {.slide title="Sınıfa Koşullu CIFAR-10 Örnekleri"}

<!--en:251414b2-->
[İstenen 10 Sınıfın Görselleştirilmesi]{.kicker}

<!--en:f92e0b4b-->
EMA üreticisi `ema_G` üzerinden istenen $10$ CIFAR-10 sınıfının her biri için $9$ rastgele gizil çekiliş üretmek:

<!--en:e5968fe0-->
::: {.slide title="Değerlendirmede Birbirine Dik Üç Hata Ekseni"}

<!--en:f7ca5205-->
[Değerlendirme Sınıflandırması]{.kicker}

<!--en:fa42de42-->
- **Eksen 1: Yanlış sınıf ($q(\cdot \mid c) = p(\cdot \mid c')$):** Bağımsız bir **hakem sınıflandırıcıyla** anında yakalanır; buna karşılık marjinal karışım eşleşiyorsa marjinal FD ve $\mathrm{MMD}^2$ buna tamamen kördür.

<!--en:b32225f8-->
- **Eksen 2: Düşük örnek sadakati (bulanıklık/kusurlar):** **Marjinal FD** ve **sınıf bazlı $K$-NN kesinliğiyle** yakalanır.

<!--en:8e3ffc59-->
- **Eksen 3: Düşük sınıf içi çeşitlilik (prototip çökmesi):** Hakem doğruluğu ve kesinlik gerçekte kurallı prototipleri *ödüllendirir*; $c$ sınıfı içindeki mod düşmesini yakalamak için **sınıf bazlı $K$-NN duyarlılığı** gereklidir.

<!--en:69c92dd6-->
::: {.slide title="Hakem CNN ile Sınıf Uyumunun Ölçülmesi" layout="tall-output"}

<!--en:5c465d26-->
[Eksen 1: Koşul Uyumu]{.kicker}

<!--en:fcb77a4b-->
3 bloklu CIFAR-10 sınıflandırıcısı `FeatureCNN` (yatay çevirmeler ve 4 piksellik kaydırmalarla) bağımsız hakem olarak $15$ dönem boyunca eğitilir ($78\%$ test doğruluğu) ve doğruluğu sınıf başına üretilen $500$ görüntü üzerinde değerlendirilir:

<!--en:a484acf4-->
- **Gerçek fotoğraflara yakın eşleşme:** $10$ sınıf üzerindeki ortalama sınıf uyumu **$0.72\text{--}0.74$** düzeyindedir ve hakemin gerçek CIFAR-10 test görüntülerindeki doğruluğunun ($0.78$) yalnızca $4\text{--}6$ yüzde puanı altındadır.

<!--en:1c353cef-->
- Hem gerçek hem de üretilmiş görüntülerde en zor sınıf *cat* ($0.51\text{--}0.58$), en kolay sınıflar ise *automobile/ship/truck* ($\ge 0.79$) olarak çıkar.

<!--en:c71b18e0-->
::: {.slide title="Marjinal Öznitelik Uzaklıkları ve Gerçek Test Tabanı"}

<!--en:c9b0e3eb-->
[Eksen 2: Marjinal Dağılım Eşleşmesi]{.kicker}

<!--en:9614ffd7-->
$10{,}000$ CIFAR-10 test görüntüsünü $5{,}000$ görüntülük bir referans kümesine (`f_real`, sınıf başına $500$) ve $5{,}000$ görüntülük bir gerçek tabana (`f_real2`, sınıf başına $500$) bölmek, üretilen $5{,}000$ görüntümüzü hakemin 128 boyutlu öznitelik uzayında kıyaslar:

<!--en:1742ec37-->
- Üretilen küme $\mathrm{FD} \approx 1.6\text{--}2.0$ ($\approx 0.15$ olan sonlu örneklem gerçek tabanının $10\text{--}12\times$ katı) ve $\mathrm{MMD}^2 \approx 0.11$ puanı alır; ikinci bir gizil çekiliş FD değerini $< 0.1$ oynatır. Ham üretici çıktılarının $1\%$ altındaki bir kısmı kırpma öncesinde $[-1, 1]$ aralığının dışına taşar.

<!--en:4d55e56d-->
::: {.slide title="CIFAR-10 Üzerinde Sınıf Bazlı Kesinlik ve Duyarlılık"}

<!--en:b25ff3f4-->
[Eksen 3: Sınıf İçi Kapsam]{.kicker}

<!--en:c2033cd1-->
$c$ sınıfının $500$ referans test görüntüsüne karşı **her $c$ sınıfının kendi içinde ayrı ayrı** 3-NN kesinlik ve duyarlılığı hesaplamak, örnek gerçekçiliğini sınıf içi çeşitlilikten ayırır:

<!--en:934b30f2-->
- **Gerçek tabandan daha yüksek kesinlik ($0.85$ karşısında $0.90$):** Üretilen öznitelikler her gerçek sınıf kümesinin yüksek yoğunluklu çekirdeğinin iyice içinde yer alır.

<!--en:c4c4d1ad-->
- **Daha düşük duyarlılık ($0.83$ karşısında $0.58$) ve $20\%$ daha düşük sınıf içi varyans:** Gerçek test görüntülerinin kabaca $42\%$ kadarının kendi 3-NN yuvarı içinde hiçbir üretilmiş komşusu yoktur; bu da üreticinin her sınıfın tam çeşitliliğini kapsamak yerine kurallı sınıf modlarının yakınında yoğunlaştığını gösterir.

<!--en:7edc716d-->
::: {.slide title="Prototip Tuzağı: Uyum Çökmeyi Ödüllendirir"}

<!--en:5c23d9ff-->
[Kütle Merkezi Prototip Dayanak Çizgisi]{.kicker}

<!--en:43892040-->
Yüksek sınıflandırıcı uyumu ve yüksek kesinliğin çeşitlilikteki bir çökmeyi gizleyebileceğini kanıtlamak için, sınıf başına kendi sınıf öznitelik merkezine en yakın $100$ gerçek taban görüntüsünü seçerek bir **prototip dayanak çizgisi** kurulur:

<!--en:11111af9-->
**Prototip paradoksu:** Sınıf başına yalnızca en tipik $100$ gerçek görüntüyü seçmek **sınıf uyumunu** $\approx 0.9$ düzeyine ($\approx 0.8$ düzeyindeki rastgele gerçek görüntüleri geçerek) ve **kesinliği** $\approx 0.97$ düzeyine yükseltirken, **duyarlılığı** $\approx 0.85 \to \approx 0.37$ düzeyine çökertir ve **FD** değerini yedi kat kötüleştirir ($0.43 \to \approx 3$). BigGAN'ın *budama hilesi*, $z \in [-\tau, \tau]$ budaması yaparak bu ödünleşimi bilinçli olarak kullanır.

<!--en:ad79f5b3-->
::: {.slide title="Kavram Kontrolü: Koşullu Eleştirmenler ve Ölçütler"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:3d0bf752-->
Koşullu GAN mimarileri ve değerlendirmesi hakkındaki anlayışınızı sınayın:

<!--en:31ef847f-->
1. **Sınıflar arasında eleştirmen puanlarını karşılaştırmak:** CIFAR-10 üzerinde aynı sınıf RpGAN eğitiminden sonra izdüşümlü eleştirmeniniz gerçek kedilerde $+4.2$, gerçek kamyonlarda ise $-1.5$ ortalama puana sahip. Bu durum eleştirmenin kedileri kamyonlardan daha gerçekçi bulduğu anlamına mı gelir?

<!--en:4d23db7f-->
2. **Gizil budamanın etkisi ($\tau \downarrow$):** BigGAN budama hilesi her gizil koordinatı $[-\tau, \tau]$ aralığına budanmış standart normal dağılımdan örnekler. $\tau$ değeri $\infty$ düzeyinden $0.5$ düzeyine doğru azaldıkça sınıf uyumu, sınıf bazlı kesinlik, sınıf bazlı duyarlılık ve FD hangi yönde hareket eder?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:bb8aa35a-->
1. **Hayır.** Aynı sınıf eşleştirmesi yalnızca aynı $c$ sınıfı içindeki $D(x, c) - D(x', c)$ farklarını değerlendirdiğinden, sınıf bazlı keyfi bir $\zeta_c$ kayması eklemek amacı değiştirmez. Farklı sınıfların puanları ortak bir ölçek üzerinde değildir.

<!--en:60d05002-->
2. $z$ değişkenini budamak üretilen örnekleri her sınıfın yüksek yoğunluklu kütle merkezine doğru çekerek **en yakın merkezli prototip dayanak çizgisini** taklit eder: **sınıf uyumu ve kesinlik artarken**, **sınıf bazlı duyarlılık düşer** ve **FD kötüleşir (yani büyür)**.

<!--en:11d1870d-->
::: {.slide title="Kavram Kontrolü: Koşullu Eleştirmenler ve Ölçütler (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:48824d90-->
3. **Eleştirmeni eğitim sonrası sınıflandırıcı olarak kullanma:** Kayması düzeltilmiş en uygun koşullu $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ eleştirmeni, üretici yakınsadıkça ($q(\cdot \mid c) \to p(\cdot \mid c)$) neden rastgele tahmin sınıflandırma doğruluğuna ($1/10$) düşmek zorundadır?

<!--en:23db34b8-->
**Yanıt:**

<!--en:4e490368-->
3. Bayes kuralı uyarınca $D^\star(x, c) - D^\star(x, c')$ $= \log \frac{p(c \mid x)}{p(c' \mid x)} - \log \frac{q(c \mid x)}{q(c' \mid x)}$ olur. $q(\cdot \mid c) \to p(\cdot \mid c)$ iken üretilen sonsal gerçek sonsalla eşleşir ve her $c$ sınıfı için $D^\star(x, c) \to 0$ olur.

<!--en:1c6494ff-->
::: {.slide title="Özet: Koşullu GAN'lar ve Değerlendirme"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:5f6d474b-->
| Bileşen / ölçüt | Matematiksel biçim | Temel değişmez veya kör nokta | Koşullu GAN'lardaki pratik rolü |

<!--en:ee7b7bc0-->
| **Koşullu log-kayıp oyunu** | $\max_D V = \mathbb{E}_c[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$ | En uygun eleştirmen $D^\star(x, c) = \log \frac{p(x \mid c)}{q(x \mid c)}$ | Her $q(\cdot \mid c) = p(\cdot \mid c)$ koşullu dilimini eşleştirir |

<!--en:3c33657f-->
| **Öznitelik modülasyon katmanı** | $\mathrm{Modulate}(h, c) = a(c) \odot h + b(c)$ | İlkleme $a = \mathbf{1}, b = \mathbf{0}$ (birim dönüşüm); seyrek satır gradyanları | Her üretici bloğuna sınıf/altyazı/zaman adımı enjekte eder |

<!--en:807e8f79-->
| **İzdüşümlü eleştirmen başlığı** | $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$, $\;e_c = u_c - w_c$ | $\log\frac{p(c \mid x)}{q(c \mid x)} + \log\frac{p(x)}{q(x)}$ ayrışımından türetilir | Yansız koşullu eleştirmen (AC-GAN entropi yanlılığından kaçınır) |

<!--en:f0a4cc2e-->
| **Aynı sınıf RpGAN eşleştirmesi** | $-\mathbb{E}_c[\log\sigma(D(x, c) - D(x', c))]$ | Sınıf bazlı $D(x, c) + \zeta_c$ kaymalarına değişmez | Ayrılmış sınıf içi çift doğruluğunu $\hat{P}(D(x,c) > D(x',c))$ izleyin |

<!--en:de48a264-->
| **Hakem uyumu ve kesinlik** | $\hat{P}(\text{referee}(G(z, c)) = c)$ ve 3-NN gerçek yuvar kapsamı | Sınıf içi çökmeye kördür (prototipleri ödüllendirir) | Sınıfa bağlılığı ve örnek başına gerçekçiliği ölçer |

<!--en:8f74ecf3-->
| **Sınıf bazlı 3-NN duyarlılığı ve FD** | Üretilmiş yuvarlara düşen gerçek $c$ sınıfı test oranı | $n$ örneklem kümesi boyutuna duyarlıdır | Sınıf içi mod düşmesini ve prototip çökmesini yakalar |

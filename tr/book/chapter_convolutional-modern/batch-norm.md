<!--en:d8eab9a9-->
# Normalleştirme Katmanları

<!--en:e56249eb-->
:numref:`sec_lenet` içinde LeNet modelini eğittiğimizde bir MLP için pürüzsüz çalışan öğrenme oranı çökmüştü: 0.1 oranında doğrulama doğruluğu birkaç dönem boyunca şans seviyesinde oyalanıp on dönem sonunda yalnızca yaklaşık %73'e ulaşmış, bizi öğrenme oranını yirmi kat artırarak 2.0'a çıkarmaya ve ~%89 düzeyine erişmek için 30 dönem eğitmeye zorlamıştı. Aynı kırılganlıkla :numref:`sec_blocks` içinde de karşılaştık: 0.1 tepe öğrenme oranı VGG'yi temizce eğitirken NiN ve GoogLeNet modellerinin takılmasına veya ıraksamasına yol açtı. Beş katmanlı bir ağ kendi adım büyüklüğüne karşı bu denli duyarlı olmamalıdır. Kullanılabilir öğrenme oranı neden mimariye bu kadar hassas biçimde bağlıdır ve bu kırılganlığı ortadan kaldırmak için ağın içine bir katman yerleştirebilir miyiz?

<!--en:e8b34625-->
Temel neden, sinyal ve gradyan ölçeklerinin derinlik boyunca yayılırken kaymasıdır. LeNet'in dört sigmoid katmanının her biri geri yayılan gradyanları en az $1/4$ çarpanıyla küçültür; bu da ilk katmanları sonraki katmanlara kıyasla çok küçük güncellemelerle baş başa bırakır ve tek bir öğrenme oranının tüm ağa uymasını engeller. Her katman bir sonrakine giren aktivasyonları yeniden ölçeklediğinden derinlik eklemek sorunu daha da ağırlaştırır. ReLU aktivasyonları ve dikkatli ilkleme (:numref:`subsec_he_init`) sıfırıncı adımda aktivasyon varyansını dengelese de gradyan güncellemeleri ağırlıkları hareket ettirmeye başladıktan sonra bu ölçekleri hizada tutan hiçbir mekanizma yoktur.

<!--en:e37f2d69-->
*Yığın normalleştirme* :cite:`Ioffe.Szegedy.2015`, eğitim boyunca bu sorunu dinamik olarak çözer. Bir katmanın doğrusal olmayan dönüşümünün hemen öncesine yerleştirildiğinde mevcut mini yığının ortalamasını ve varyansını kullanarak her özniteliği standartlaştırır, ardından öğrenilmiş bir ölçek ve kaydırma uygular. Bu yalın dönüşüm hem ileri aktivasyonları hem de geri gradyanları kararlı kılarken normalleştirilmiş her katmanı ağırlıkların yeniden ölçeklenmesine karşı değişmez hale getirir. Aşağıda gözlemleyeceğimiz üzere yığın normalleştirme eklemek, LeNet'in yalnızca MLP öğrenme oranında değil 300 katlık bir adım büyüklüğü aralığında temizce eğitilmesini sağlar. Bir sonraki bölümün artık bağlantılarıyla birlikte yığın normalleştirme yüz katmanı aşan derinlikteki ağların kapısını açtı; üstelik araştırmacılar tam deneysel gücünün arkasındaki mekanizmaları bugün bile tartışmaya devam ediyor. Bununla birlikte yığın normalleştirme bir mini yığın içindeki örnekleri birbirine bağladığından mini yığınlar çok küçüldüğünde başarımı düşer; bu bölümün ikinci yarısında her örneği kendi içinde normalleştiren *katman normalleştirme* ve *grup normalleştirmeyi* tanıtıyoruz.

<!--en:22ec41e3-->
## Yığın Normalleştirme

<!--en:8b3ff613-->
### Mini Yığın Üzerinde Standartlaştırma

<!--en:e224ffde-->
$m$ örnekten oluşan bir $\mathcal{B}$ mini yığını boyunca tam bağlı bir katmanın hesapladığı ve $x_1, \ldots, x_m$ skaler değerlerini üreten tek bir aktivasyon öncesi özniteliği ele alalım. Yığın normalleştirme bunların mini yığın üzerindeki örneklem ortalamasını ve örneklem varyansını hesaplar:

<!--en:3cc0f4e3-->
ve her değeri şu ifadeyle dönüştürür:

<!--en:14583b99-->
Kesir, özniteliği mini yığın boyunca sıfır ortalamaya ve 1'in hemen altındaki $\hat{\sigma}^2_\mathcal{B} / (\hat{\sigma}^2_\mathcal{B} +
\epsilon)$ varyansına standartlaştırır. Çok küçük $\epsilon > 0$ sabiti (tipik olarak $10^{-5}$), mini yığındaki tüm elemanlar çakıştığında sıfıra bölmeye karşı koruma sağlar. Birden çok özniteliğe sahip bir katmanda her öznitelik kendi mini yığın ortalaması ve varyansı kullanılarak bağımsız biçimde normalleştirilir.

<!--en:8a3b4680-->
Somut bir kontrol olarak $(2, 4, 6, 8)$ dörtlüsünün ortalaması 5 ve varyansı $(9 + 1 + 1 + 9)/4 = 5$ olup ($\epsilon$ farkına kadar) $(x_i - 5)/\sqrt{5} \approx (-1.34, -0.45, 0.45, 1.34)$ değerlerine standartlaşır. Dikkat edilirse $(20, 40, 60, 80)$ ve $(102, 104, 106, 108)$ dizileri de bire bir aynı dört sayıya eşlenir: standartlaştırma gelen özniteliğin hem keyfi ölçeğini hem de kaymasını soyup atar.

<!--en:9120362f-->
Ancak sıfır ortalama ve birim varyans kendisinden sonra gelen her aktivasyon fonksiyonu için ideal olmak zorunda değildir; örneğin bir sigmoid birim varyanslı girdiler üzerinde neredeyse doğrusal davranır. Tam temsil serbestliğini geri kazandırmak için :eqref:`eq_batchnorm` her öznitelik için $\gamma = 1$ ve $\beta = 0$ ile ilklenen ve ağ ağırlıklarıyla birlikte eğitilen öğrenilebilir bir $\gamma$ *ölçeği* ve $\beta$ *kaydırması* tanımlar. $\gamma$ ve $\beta$ parametrelerini veri kümesinin gerçek standart sapmasına ve ortalamasına ayarlamak (mini yığın örnekleme dalgalanmalarına kadar) özgün normalleştirilmemiş özniteliği geri verdiğinden yığın normalleştirme ağın ifade gücünü azaltmaz.

<!--en:b651f2b7-->
### Ölçek Değişmezliği

<!--en:cf7aaf74-->
Öznitelik ölçeğini soyup atmak optimizasyon üzerinde iki güçlü etki doğurur. İlki doğrudandır ve yığın normalleştirmenin LeNet'i nasıl kurtardığını hemen açıklar: Bir öznitelik mini yığın boyunca çok az değiştiğinde (örneğin $1/2$ yakınında kümelenmiş doygun sigmoidlerden geçtikten sonra), çok küçük standart sapması $\hat{\sigma}_\mathcal{B}$ değerine bölmek ileri geçişte birim varyansı geri yükler ve zincir kuralı gereği geri yayılan gradyanını da aynı $1/\hat{\sigma}_\mathcal{B}$ çarpanıyla büyütür. Hem kaybolan sinyaller hem de kaybolan gradyanlar kendiliğinden yeniden ölçeklenir.

<!--en:23531496-->
İkinci etki daha incedir ve doğrudan katman ağırlıklarının üzerinde işler. $i$ örneğinin aktivasyon öncesi değeri için $x_i = \mathbf{w}^\top \mathbf{h}_i + b$ yazalım. $\mathbf{w}$ ve $b$ parametrelerini herhangi bir pozitif $a > 0$ sabitiyle ölçeklemek her $x_i$ değerini, ortalamalarını ve standart sapmalarını $a$ ile ölçekleyerek ($\epsilon$ ihmal edildiğinde) normalleştirilmiş çıktıyı değiştirmeden bırakır:

<!--en:a30e3f63-->
Sonuç olarak kayıp, $\mathbf{w}$ vektörünün Öklid normuna değil yalnızca *yönüne* bağlıdır. Her iki tarafın $\mathbf{w}$ vektörüne göre türevini almak, $a \mathbf{w}$ noktasındaki gradyanın $\mathbf{w}$ noktasındaki gradyanın $1/a$ katına eşit olduğunu gösterir :cite:`Ioffe.Szegedy.2015`: Küçük ağırlıklar daha büyük gradyanlar alırken büyük ağırlıklar daha küçük gradyanlar alır.

<!--en:e2a9f2c0-->
Aşırı saldırgan bir $\eta$ öğrenme oranı seçtiğimizde ne olacağını düşünelim. Kayıp $\mathbf{w}$ vektörünün yarıçapsal ışını boyunca sabit olduğundan $\mathbf{g}$ gradyanı $\mathbf{w}$ vektörüne diktir; dolayısıyla her SGD adımı ağırlık normunu kesin olarak büyütür: $\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$. Aşırı büyük bir adım $\|\mathbf{w}\|$ normunu hızla şişirir, bu da sonraki tüm gradyanları aynı çarpanla küçülterek büyük öğrenme oranları için yerleşik ve kendi kendini dengeleyen bir geri besleme döngüsü yaratır :cite:`Arora.Li.Lyu.2019`.

<!--en:c1c22d9c-->
Bu analizin çekincelerini aklınızda tutun. Kesin konuşmak gerekirse bu analiz ağırlık sönümü olmayan yalın SGD varsayar (ağırlık sönümü altında ağırlık normları dışa doğru gradyan büyümesinin içe doğru çürümeyi dengelediği bir denge noktasına ulaşır); yalnızca hemen ardından normalleştirme gelen katmanlar için geçerlidir (bir sınıflandırıcının son çıktı katmanı için değil) ve ağırlık normları büyümeden önceki ilk birkaç adımda ıraksamayı durduramaz. Bu çekincelere rağmen ölçek değişmezliği, normalleştirilmiş ağların neden çok daha geniş öğrenme oranı aralıklarına tahammül ettiğine ilişkin en berrak açıklamamızı sunar.

<!--en:5a5aaace-->
### Tam Bağlı ve Evrişim Katmanları

<!--en:6e69d93b-->
$\mathbf{W}$ ağırlıklarına, $\mathbf{b}$ ek girdisine ve doğrusal olmayan $\phi$ dönüşümüne sahip tam bağlı bir katman için yığın normalleştirme, :citet:`Ioffe.Szegedy.2015` çalışmasında önerildiği üzere afin dönüşüm ile aktivasyon fonksiyonunun arasına yerleştirilir:

<!--en:5692d9dc-->
Burada her çıktı birimi kendi mini yığın ortalaması, varyansı, $\gamma_j$ ve $\beta_j$ parametrelerine sahip ayrı bir öznitelik olarak ele alınır.

<!--en:0b65ca2f-->
Bir evrişim katmanında yığın normalleştirme, her çıktı *kanalını* tek bir öznitelik sayıp hem $m$ mini yığın örneği *hem de* tüm $p \times q$ uzamsal konumlar üzerinden (kanal başına $m \cdot p \cdot q$ değer) tek bir ortalama ve varyans hesaplayarak ötelemeye eşdeğişimi korur. LeNet'in ilk evrişim katmanında (128 yığın boyutuyla $28 \times 28$ boyutlu 6 kanal) her kanalın istatistikleri $128 \cdot 28 \cdot 28 = 100{,}352$ elemanı bir araya getirir; bu, yoğun bir katmandaki birim başına 128 elemandan çok daha kararlıdır. Normalleştirilmiş katmanın ötelemeye eşdeğişimli kalması için her kanal benzer biçimde tüm uzamsal koordinatlar boyunca tek bir skaler $\gamma$ ve $\beta$ paylaşır.

<!--en:8ac5cc0f-->
### Eğitim ve Tahmin

<!--en:875adeaa-->
Çıkarım anında devreye alınmış bir model çoğu zaman her seferinde tek bir görüntüyü puanlar ve belirli bir girdi için tahmini, mini yığınını tesadüfen paylaşan diğer görüntülere bağlı olmak yerine deterministik olmalıdır. Bu nedenle yığın normalleştirme iki ayrı modda çalışır. *Eğitim modunda*, her adımdan sonra (0 ve 1 ile ilklenen) $\hat{\mu}$ ve $\hat{\sigma}^2$ üstel hareketli ortalamalarını güncellerken :eqref:`eq_batchnorm` içindeki gibi mevcut mini yığının istatistiklerini kullanarak normalleştirir:

<!--en:07007bfa-->
$\rho$ *sönümleme* katsayısı bu hareketli istatistiklerin etkin penceresini yönetir: $k$ adım önceki bir mini yığın $(1 - \rho)\rho^k$ ağırlığını taşır. $\rho = 0.9$ değerinde ağırlıklar yaklaşık her yedi adımda bir yarıya iner ve kabaca en son $1/(1 - \rho) = 10$ mini yığın üzerinden ortalama alır (Fashion-MNIST dönemi başına 128 boyutlu 469 mini yığın içinden). *Tahmin modunda* katman bu hareketli tahminleri dondurur ve her girdiyi onlarla normalleştirerek yığın normalleştirmeyi sabit ve belirlenimci bir afin dönüşüme indirger. Dolayısıyla tıpkı seyreltme (:numref:`sec_dropout`) gibi yığın normalleştirme de eğitim ve değerlendirme sırasında farklı davranır.

<!--en:7fa1e9f4-->
Kütüphaneler arasındaki kötü şöhretli bir API tutarsızlığına dikkat edin: Bazı çerçeveler $\rho$ parametresine `momentum` adını verirken diğerleri $1 - \rho$ değerine `momentum` adını verir; üstelik ikisinin de optimizasyon momentumuyla hiçbir ilgisi yoktur. Bu bölüm boyunca $\rho = 0.9$ ve $\epsilon = 10^{-5}$ değerlerini standart kabul ediyor, bir çerçevenin varsayılanları farklı olduğunda bunları açıkça geçiriyoruz.

<!--en:6275dcac-->
## Sıfırdan Gerçekleştirim

<!--en:82349654-->
Aşağıda `batch_norm`, hem tam bağlı (iki boyutlu) hem de evrişimli (dört boyutlu) girdiler için eğitim ve tahmin modları genelinde hem :eqref:`eq_batchnorm` hem de :eqref:`eq_bn_running` ifadelerini gerçekleştirir.

<!--en:36418d60-->
Görüntüler (örnekler, kanallar, yükseklik, genişlik) biçiminde saklandığından kanal ekseni 1'dir.

<!--en:739885b6-->
Görüntüler (örnekler, yükseklik, genişlik, kanallar) biçiminde saklandığından kanal ekseni sonuncudur.

<!--en:de3e3273-->
`batch_norm` fonksiyonunu bir `BatchNorm` katmanı içine sarmak iki ayrı durum türünün izlenmesini gerektirir: optimize edicinin güncellediği öğrenilebilir parametreler (`gamma` ve `beta`) ile optimize edicinin yok saydığı ama modülün ağırlıklarıyla birlikte diske kaydettiği ve GPU'lara aktardığı eğitilemez arabellekler (`moving_mean` ve `moving_var`).

<!--en:dcb6990a-->
`autograd.is_training()`, `autograd.record()` içinde doğrudur (Trainer her eğitim adımını kaydeder); bu yüzden modun kendi bayrağına ihtiyacı yoktur. Hareketli tahminler hiç gradyan almayan `grad_req='null'` ayarlı parametrelerdir.

<!--en:1716b73d-->
`register_buffer`, `model.to(device)` çağrısının taşıdığı ve `state_dict()` çağrısının kaydettiği ama `parameters()` çağrısının döndürmediği bir tensör kaydeder. `self.training` özniteliğini, Trainer sınıfının eğitim ve doğrulama öncesinde çağırdığı `model.train()` ve `model.eval()` metotları ayarlar.

<!--en:02781d76-->
`add_weight(..., trainable=False)`, katmanın kaydettiği fakat optimize edicinin yok saydığı değişkenler oluşturur. Keras eğitim adımları sırasında `call` yöntemine `training=True` geçirir.

<!--en:b37493b3-->
NNX hareketli tahminleri `BatchStat` değişkenlerinde tutar; optimize edici yalnızca `Param` nesnelerini güncellediği için bunları yok sayar. Trainer, `deterministic=False` ile modelin bir eğitim görünümünü ve `deterministic=True` ile bir tahmin görünümünü oluşturur; `set_view` bu bayrağı alır.

<!--en:41d61185-->
Sıfırdan gerçekleştirimimizi doğrulamak için ortalaması 2 ve standart sapması 3 ile çekilmiş altı kanallı, $28 \times 28$ boyutlu 128 öznitelik haritasından oluşan özdeş bir mini yığın üzerinde hem `BatchNorm` katmanımızı hem de çerçevenin yerleşik katmanını (her biri $\rho = 0.9$ ve $\epsilon = 10^{-5}$ ile) çalıştırıyoruz. Aşağıda her çıktı kanalının ortalamasının 0 ve varyansının 1 olduğunu, çıktımızın çerçevenin yerleşik katmanıyla eşleştiğini ve tek bir adımdan sonra hareketli ortalamaların düzgün güncellendiğini kontrol ediyoruz.

<!--en:a9c1549e-->
Artık her kanalın tek hassasiyetli yuvarlama hatasına kadar sıfır ortalaması ve birim varyansı vardır; gerçekleştirimimiz de yerleşik katmanla $10^{-6}$ hata payı içinde eşleşir. Tek bir mini yığından sonra hareketli ortalamalar 0 noktasından 2 olan mini yığın ortalamasına doğru yolun $1 - \rho = 0.1$ kesri kadar ilerlemiştir.

<!--en:867943c9-->
`nn.BatchNorm2d(6)`, PyTorch'un bizim $\rho = 0.9$ değerimize karşılık gelen varsayılan `momentum=0.1` ayarını kullanır.

<!--en:43014826-->
## Yığın Normalleştirmeli LeNet

<!--en:a445abe5-->
Şimdi LeNet modeline (:numref:`sec_lenet`) geri dönelim ve yığın normalleştirmeyi sınayalım. Bire bir aynı Xavier ilklemesini koruyan `BNLeNet`, LeNet'in dört gizli katmanının (6 ve 16 kanallı evrişimler ile 120 ve 84 birimlik yoğun katmanlar) her birinden sonra, her sigmoid aktivasyonunun hemen öncesine yerleşik bir yığın normalleştirme katmanı ekler. Burada bu dört katmanda ek girdileri devre dışı bırakıyoruz: mini yığın ortalamasını çıkarmak, yığın normalleştirmenin hemen öncesindeki toplamsal her ek girdiyi tamamen sadeleştirirken onun görevini $\beta$ devralır. Normalleştirilmiş $6 + 16 + 120 + 84 = 226$ özniteliğin tamamında 226 ek girdiyi 226 adet $(\gamma, \beta)$ çiftiyle değiştirmek LeNet'in 61 706 parametresine yalnızca 226 eğitilebilir parametre ekler.

<!--en:6a087edb-->
Gluon'un `BatchNorm` katmanı varsayılan olarak $\rho$ olan `momentum=0.9` ve `epsilon=1e-5` kullanır. `init.Xavier()`, evrişim ve yoğun katmanların ağırlıklarını Xavier tekdüze dağılımından çeker ve her yığın normalleştirme katmanının ölçek ve kaydırmasını 1 ile 0 değerlerinde bırakır.

<!--en:42205d61-->
`LazyBatchNorm2d` dört eksenli bir girdinin her kanalını, `LazyBatchNorm1d` ise iki eksenli bir girdinin her özniteliğini normalleştirir. Varsayılanları olan `momentum=0.1` ve `eps=1e-5`, bizim $\rho = 0.9$ ve $\epsilon$ değerlerimizdir. `BNLeNet`, LeNet'in `weight_init` fonksiyonunu yeniden kullanır; sıfırlayacağı bir ek girdi yalnızca çıktı katmanında bulunur.

<!--en:5733f14b-->
Keras'ın `BatchNormalization` katmanı varsayılan olarak `momentum=0.99` ve `epsilon=1e-3` kullandığından $\rho = 0.9$ ve $\epsilon = 10^{-5}$ geçiriyoruz. Buradaki `momentum`, bizim gerçekleştirimimizde olduğu gibi $\rho$ değeridir. Xavier ilklemesi (`glorot_uniform`) ve çıktı katmanı için sıfır ek girdi Keras varsayılanlarıdır.

<!--en:41658cf6-->
Flax'ın `nnx.BatchNorm` katmanı varsayılan olarak `momentum=0.99` kullandığından $\rho = 0.9$ geçiriyoruz; `epsilon` varsayılan olarak $10^{-5}$ değerindedir. Ayrıca varsayılan olarak varyansı karelerin ortalaması eksi ortalamanın karesi biçiminde hesaplar; ortalama standart sapmaya kıyasla büyük olduğunda bu yöntem hassasiyet kaybeder. `use_fast_variance=False` ise bizim gerçekleştirimimiz gibi kare almadan önce ortalamayı çıkarır. Flax varsayılan olarak
`'SAME'` dolgusu kullandığından ikinci evrişim
`'VALID'` ister ve düzleştirilmiş çıktının $16 \cdot 5 \cdot 5 = 400$ elemanı vardır.

<!--en:e5fbde30-->
Eğitimden önce tahmin modu ile öğrenme oranı arasında ince bir etkileşim öne çıkar. Hareketli ortalamalar yaklaşık on mini yığın geriden geldiği için ağ ağırlıkları hâlâ hızla değişirken bu ortalamalar ağın biraz bayat bir anlık görüntüsünü betimler. Bu yalnızca kuramsal bir ayrıntı değildir: sabit 0.1 öğrenme oranı altında `BNLeNet` modelinin tahmin modu doğrulama doğruluğu son dönem de dahil tekil dönemlerde aniden 10 yüzde puan veya daha fazla çökebilir. Öğrenme oranını pürüzsüzce sıfıra indirmek bu sorunu temizce çözer: adım büyüklüğü küçüldükçe ağırlıklar durulur ve hareketli ortalamalar son ağa kilitlenir. Bu nedenle :numref:`sec_alexnet` içindeki ısınma ve kosinüs çizelgesini (:numref:`chap_optimization` içinde daha ayrıntılı incelenir) `num_steps` adımlarının ilk onda birinde ısınacak biçimde yeniden kullanıyor ve her iki modelin de bire bir aynı çizelgeyi paylaşması için `d2l.LeNet` modelini bir `CosineLeNet` alt sınıfıyla sarıyoruz.

<!--en:74f1f1c6-->
Özdeş ayarlar altında (tepe öğrenme oranı 0.1, yığın boyutu 128 ve 10 dönem) hem `CosineLeNet` hem de `BNLeNet` modellerini eğitelim ve doğrulama doğruluğunu dönem dönem izleyelim.

<!--en:ac6f42a5-->
`curves` içinde saklanan dönem bazlı doğrulama doğruluğu yörüngelerini çizmek `CosineLeNet` ile `BNLeNet` modellerinin yakınsama hızını doğrudan karşılaştırır.

<!--en:e5d7e7da-->
Uç nokta performanslarını karşılaştırmak üzere her iki model için `curves` içinden son 10 dönemlik doğrulama doğruluğu `acc[-1]` değerini de yazdırıyoruz.

<!--en:a2d5d289-->
Yığın normalleştirme olmadan LeNet ilk iki ila beş dönem boyunca şans seviyesinde (%10) takılı kalır ve on dönem sonunda yalnızca %60 civarına ulaşır (:numref:`sec_lenet` içindeki %73 değerinden daha düşüktür; bunun makul nedeni kosinüs azalmasının ortalama adım büyüklüğünü yarıya indirmesidir). Yığın normalleştirmeyle bire bir aynı mimari daha ilk döneminde %70 sınırını aşar ve on dönem sonunda ~%88 düzeyine tırmanarak normalleştirilmemiş LeNet'in yirmi kat yüksek öğrenme oranı ve üç kat fazla dönemle ulaşabildiği %88–90 başarımını neredeyse yakalar. Öğrenme oranı sıfıra yumuşatılırken son dönemlerde eğri de son derece pürüzsüz biçimde düzleşir. Yalnızca 226 parametre eklemek ağın temsil kapasitesini genişletmedi; yalnızca her katmanın aktivasyonlarını ve gradyanlarını sağlıklı bir ölçeğe taşıdı.

<!--en:356e3195-->
Ne var ki tek bir öğrenme oranında karşılaştırma yapmak önemli bir soruyu açıkta bırakır: Yığın normalleştirme yalnızca en uygun noktayı farklı bir adım büyüklüğüne mi kaydırdı, yoksa çalışılabilir öğrenme oranlarının aralığını gerçekten genişletiyor mu? Bunu öğrenmek için tepe öğrenme oranlarını 0.03 ile 10 arasındaki 300 katlık bir aralıkta tarıyor ve her iki model için 10 dönem sonundaki doğrulama doğruluğunu çiziyoruz.

<!--en:e97c29d2-->
Tarama kesin bir yanıt verir. Yalın LeNet yalnızca 1 ile 3 çevresindeki dar bir bantta başarılı olur (%84–87 düzeyine ulaşır): Bu pencerenin altında 10 dönemde çok yavaş öğrenir, 10 değerinde ise kararsızlaşarak kimi zaman şans seviyesinde takılır. Buna karşılık `BNLeNet`, 0.03'ten 10'a kadar *her* öğrenme oranında ~%85 sınırını aşar ve 1 ve üzerindeki oranlarda ~%91 düzeyine ulaşır (0.1 oranındakinden tam üç puan daha yüksek). Normalleştirilmemiş ağın üç katlık bir aralık içinde ayarlanması gerekirken normalleştirilmiş ağ ölçek değişmezliği analizimizin tam öngördüğü biçimde 300 katlık bir aralık boyunca pürüzsüz çalışır (yine de son çıktı katmanı normalleştirilmemiş kaldığından tavan sonsuza dek uzayamaz).

<!--en:736faea4-->
Yığın normalleştirmenin derin ağlara neden bu kadar çarpıcı biçimde yardımcı olduğu iç ortak değişken kaymasının :cite:`Ioffe.Szegedy.2015` ötesine uzanır: Sonraki çalışmalar kayıp yüzeyini ve gradyanları pürüzsüzleştirdiğini :cite:`Santurkar.Tsipras.Ilyas.ea.2018`, derinlik boyunca aktivasyon ve gradyan ölçeklerini dengede tuttuğunu, büyük öğrenme oranlarının kendi kendini dengelemesi için gizli ağırlıkları ölçekten bağımsız kıldığını ve seyreltme gibi düzenlileştirme yapan hafif bir mini yığın gürültüsü kattığını gösterdi :cite:`Luo.Wang.Shao.ea.2018,brock2021nfnet`.

<!--en:172ed380-->
## Yığın İstatistikleri Olmadan Normalleştirme

<!--en:02ca3136-->
Bir örneğin çıktısını mini yığınındaki diğer örneklere bağlamak bir sinir ağı katmanı için alışılmadık bir özelliktir ve uygulamada iki zayıflık doğurur. Birincisi, yığın boyutu küçüldükçe mini yığın istatistikleri bozulur. Tek örneklik mini yığına sahip tam bağlı bir katmanın uç durumunda her eleman kendi ortalamasına eşit olur; bu da standartlaştırılmış her aktivasyonu 0 olmaya zorlar ve katman girdiden bağımsız olarak sabit bir $\beta$ çıktısı üretir. Nesne algılama ve anlamsal bölütleme gibi bellek yoğun görevler çoğu zaman GPU başına yalnızca bir veya iki yüksek çözünürlüklü görüntü sığdırabilir ki yığın istatistiklerinin en gürültülü olduğu yer tam da burasıdır. İkincisi, yığın normalleştirme eğitim ve tahmin modlarında iki farklı fonksiyon hesaplar; hareketli tahminler test anı girdileriyle uyumunu kaybettiğinde (örneğin alanlar arası ince ayardan sonra) doğruluk, ayıklanması son derece güç biçimde sessizce düşebilir.

<!--en:97dc7ae3-->
Normalleştirme istatistiklerini *her örneğin kendi içinde bağımsız olarak* hesapladığımızda bu iki kısıt da ortadan kalkar. :numref:`fig_norm_axes`, ortaya çıkan normalleştirme katmanları ailesini $N$ yığın ekseni, $C$ kanal ekseni ve $H \cdot W$ uzamsal eksenlerine sahip bir evrişim aktivasyon tensörü üzerinde karşılaştırır: Her türev bire bir aynı standartlaştırma formülünü kullanır ve yalnızca tek bir ortalama ile varyansı paylaşmak üzere hangi elemanların birlikte gruplandığı bakımından ayrılır.

<!--en:9204beca-->
![$N$ örnek, $C$ kanal ve $H\cdot W$ uzamsal konuma sahip aktivasyonlar için normalleştirme yöntemleri. Gölgeli sayılar tek bir ortalamayı ve tek bir varyansı paylaşır. Yığın normalleştirme her kanalı mini yığın ve tüm konumlar üzerinden; katman normalleştirme her örneği tüm kanallar ve konumlar üzerinden; grup normalleştirme bir kanal grubu ve tüm konumlar üzerinden; örnek normalleştirme ise tek bir kanal üzerinden ortalar. Transformer ve ConvNeXt modellerindeki katman normalleştirme tek bir konumdaki kanallar üzerinden ortalama alır.](../img/arch-norm-axes.svg)

<!--en:166c5c32-->
### Katman Normalleştirme

<!--en:c131c077-->
*Katman normalleştirme* :cite:`Ba.Kiros.Hinton.2016`, tek bir örneğin $\mathbf{x} = (x_1, \ldots, x_n)$ biçimindeki $n$ özniteliğinin tamamını kendi içinde bağımsız olarak standartlaştırır:

<!--en:c45dacf4-->
Bu, :eqref:`eq_batchnorm` ifadesinin devriğidir: tek bir özniteliğin örnekler üzerinden ortalamasını almak yerine, öznitelik başına öğrenilebilir $\gamma_j$ ölçeğini ve $\beta_j$ kaydırmasını koruyarak tek bir örneğin kendi öznitelikleri üzerinden ortalamasını alırız. Hesaba başka hiçbir örnek girmediğinden katman normalleştirme her yığın boyutunda ve hem eğitim hem de tahmin modunda özdeş davranır; hiçbir hareketli istatistiğe ihtiyaç duymaz. Uygulamada "katman normalleştirme" kapsamında toplanan tam eksenler mimariye bağlıdır: evrişim tensörlerinde bir örneğin tüm kanalları ve uzamsal konumları üzerinden toplama yapabilir (:numref:`fig_norm_axes` içindeki ikinci panel); buna karşılık Transformer modelleri her belirtecin öznitelik vektörünü bağımsız normalleştirir ve ConvNeXt (:numref:`sec_convnext`) de benzer biçimde uzay boyunca toplama yapmadan her tekil pikseldeki kanal vektörünü normalleştirir (en sağdaki panel).

<!--en:fdefa096-->
### Grup ve Örnek Normalleştirme

<!--en:a2b632d1-->
Evrişim katmanları için özel olarak tasarlanan *grup normalleştirme* :cite:`wu2018groupnorm`, $c$ kanalı her biri $c/G$ kanallı $G$ gruba bölümler ve her örneği her grubun $(c/G) \cdot p \cdot q$ elemanı üzerinden standartlaştırır; ardından kanal bazlı öğrenilmiş ölçek ve kaydırma uygular. İki uç arasında pürüzsüzce aradeğerleme yapar: $G = 1$ tüm kanallar ve konumlar üzerinden toplar (:numref:`fig_norm_axes` içindeki uzamsal katman normalleştirme), $G = c$ ise her örneğin her kanalını kendi başına normalleştirir ve *örnek normalleştirme* (instance normalization) olarak bilinir. Ara seçimler (tipik olarak $G = 32$), birbiriyle ilgisiz öznitelik kanallarını tek bir ortalama ve varyansı paylaşmaya zorlamadan güvenilir istatistikler için grup başına yeterli eleman sağlar. Aşağıda 32 tensörlük bir yığın (16 kanal, 4 grup) üzerinde her `(example, group)` diliminin sıfır ortalama ve birim varyansa standartlaştığını ve ilk örneği tek başına normalleştirmenin tam yığın içinde normalleştirmekle bire bir aynı çıktıyı ürettiğini doğruluyoruz.

<!--en:66985a96-->
Beklendiği gibi her grup yuvarlama hatasına kadar sıfır ortalama ve birim varyansa ulaşır ve ilk örneğin çıktısı yığının geri kalanından kesin olarak bağımsızdır. Bu bağımsızlık bir doğruluk ödünleşimi getirir mi? Büyük yığın boyutlarında yalnızca çok küçük bir fark vardır: GPU başına 32 görüntü ve ResNet-50 ile ImageNet üzerinde :citet:`wu2018groupnorm`, yığın normalleştirme için %23.6 ilk-1 hatası bildirirken grup normalleştirme için %24.1 bildirir. Ancak GPU başına 2 görüntüye inildiğinde yığın normalleştirmenin hatası %34.7 düzeyine fırlarken grup normalleştirme %24.1 seviyesinde sabit kalır; bu da küçük GPU başı yığınlarla eğitilen algılama ve bölütleme modellerinde grup normalleştirmeyi standart tercih haline getirir.

<!--en:7737984e-->
### Normalleştiricisiz Ağlar

<!--en:1d14a901-->
Derin evrişimli ağlarda sinyal ölçeklerini düzgün tutmanın tek yolu aktivasyon normalleştirmesi değildir. *Normalleştiricisiz ağlar* (NFNet modelleri) :cite:`brock2021nfnet`, tek bir normalleştirme katmanı bile kullanmadan derin ResNet tarzı mimarileri en ileri ImageNet doğruluğuna (yalnızca ImageNet üzerinde eğitilen modeller arasında) ulaştırdı. NFNet modelleri aktivasyonları normalleştirmek yerine doğrudan her evrişim çekirdeğinin ağırlıklarını standartlaştırarak ilklemenin (:numref:`subsec_he_init`) yalnızca sıfırıncı adımda kurduğu varyans dengesini eğitim boyunca korur ve bunu her ağırlık tensörünün normuna göre uyarlamalı gradyan kırpmayla eşleştirir. Burada NFNet modellerini gerçekleştirmeyecek olsak da başarıları aydınlatıcı bir kanıt sunar: Sinyal ölçeği aktivasyonlar yerine ağırlıklar üzerinden denetlendiğinde derin evrişimli ağların aynı derecede iyi eğitilmesi, ölçek denetiminin bir normalleştirme katmanının temel görevi olduğu görüşünü güçlü biçimde destekler.

<!--en:30ac03ff-->
## Özet

<!--en:3391a45d-->
Yığın normalleştirme yoğun bir katmanın her özniteliğini veya bir evrişim katmanının her kanalını mevcut mini yığının ortalaması ve varyansını kullanarak standartlaştırır, ardından öğrenilmiş bir ölçek ve kaydırma uygular. İleri sinyalleri ve geri gradyanları uygun ölçekte tutarak ve normalleştirilmiş katmanları ağırlık normlarına karşı değişmez kılarak, derin ağlardaki kazanımlarının tam kuramsal açıklaması açık kalsa da LeNet'in 0.03 ile 10 arasındaki tepe öğrenme oranlarında (onsuz 3 katlık banda kıyasla 300 katlık bir bant) pürüzsüzce eğitilmesini sağlar. Çıkarım anında yığın normalleştirme eğitim istatistiklerinin dondurulmuş üstel hareketli ortalamalarına geçer. Örnekler arası bağlaşım çok küçük yığın boyutlarında çöktüğünden katman normalleştirme ve grup normalleştirme istatistiklerini kesin olarak her örneğin kendi içinde hesaplayarak hem yığın boyutu duyarlılığını hem de eğitim–test modu ayrımını ortadan kaldırır. Bir sonraki bölümde ağ derinliğini yüz katmanın ötesine taşımak için yığın normalleştirmeyi artık bağlantılarla birleştiriyoruz.

<!--en:2294243a-->
## Alıştırmalar

<!--en:d11bcf56-->
1. **Yığın normalleştirmeden önce ek girdi.** `BNLeNet`, normalleştirilmiş dört katmanını ek girdisiz kurar. Yığın normalleştirmeden önce bir $\mathbf{b}$ ek girdisi eklemenin ne eğitim modu çıktısını ne de ağırlık gradyanlarını değiştirdiğini ve $\partial L / \partial \mathbf{b} = \mathbf{0}$ olduğunu :eqref:`eq_batchnorm` üzerinden gösterin. Tahmin modunda böyle bir ek girdiye ne olur?

<!--en:e2e993ff-->
1. [code] **Öğrenme oranı tavanı.** Bu bölümün taramasında `BNLeNet`, 10'a kadar her tepe oranda temizce eğitildi.
    1. `BNLeNet` için taramayı 30, 100 ve 300 tepe oranlarına genişletin. Eğitim nerede çöker?
    1. Doğrusal çıktı katmanı, ardından yığın normalleştirme gelmeyen tek ağırlık katmanıdır. Çıktı katmanının öğrenme oranını 0.1 değerinde sabit tutarken normalleştirilmiş katmanların tepe oranını 30, 100 ve 300 boyunca tarayarak tavanı onun belirleyip belirlemediğini sınayın.
    1. Hem `CosineLeNet` hem de `BNLeNet` içindeki sigmoidleri ReLU ile değiştirin ve öğrenme oranı taramasını tekrarlayın. Normalleştirilmemiş ağın çalışılabilir bandı nasıl değişir ve neden?

<!--en:e4dcb016-->
1. [code] **Hareketli ortalamalar ve yeniden hesaplanan istatistikler.** :eqref:`eq_bn_running` içindeki $\rho$ sönümlemesi hareketli istatistiklerin son kaç mini yığın üzerinden ortalama aldığını belirler.
    1. $\rho = 0.9$ ve $\rho = 0.99$ için bir mini yığının hareketli ortalamadaki ağırlığı kaç adımdan sonra en yeni mini yığının ağırlığının %1'inin altına düşer? Her iki ufku da bir Fashion-MNIST döneminin 469 adımıyla karşılaştırın.
    1. `BNLeNet` modelini sabit 0.1 öğrenme oranında (`d2l.Classifier.configure_optimizers`) 10 dönem eğitin. Her dönemden sonra modeli iki kez değerlendirin: bir kez kendi hareketli ortalamalarını kullanarak tahmin modunda ve bir kez ağırlıklar dondurulmuş halde 100 eğitim mini yığını üzerinde taze istatistikler yeniden hesapladıktan sonra. Her iki doğrulama eğrisini kosinüs çizelgesi eğrisinin yanında çizin ve aradaki farkı açıklayın.

<!--en:0090525b-->
1. [code] **Mini yığın bağlaşımı.** Yığın normalleştirme mini yığın içindeki örnekleri birbirine bağladığından eğitilmiş bir `BNLeNet` modelini doğrulama kümesi üzerinde üç yolla değerlendirin (eğitim modu geçişlerinin hareketli istatistiklerin üzerine yazmaması için önce tahmin modunu ölçün): (i) tahmin modu, (ii) 128 doğrulama yığın boyutuyla eğitim modu ve (iii) 2 (veya 1) doğrulama yığın boyutuyla eğitim modu. Ortaya çıkan üç doğruluğu açıklayın.

<!--en:79dc5ec7-->
1. [code] **Küçük yığınlı eğitim: BatchNorm ile GroupNorm/LayerNorm karşılaştırması.** ● İki evrişim katmanından sonra `BatchNorm` yerine grup normalleştirme (2 grup) ve iki gizli yoğun katmandan sonra katman normalleştirmesi (:numref:`subsec_layer-normalization-in-bn`) kullanan bir `BNLeNet` türevi oluşturun. Hem `BNLeNet` hem de bu türevi 4 ve 128 yığın boyutlarında 2 dönem eğitin. Yığın boyutu 128'den 4'e düştüğünde her modelin doğrulama doğruluğu nasıl değişir ve neden?

<!--en:bb9c5cac-->
1. [code] **Yığın normalleştirmenin geri geçişi.** ● :eqref:`eq_batchnorm` içindeki $\hat{\mu}_\mathcal{B}$ ve $\hat{\sigma}^2_\mathcal{B}$ mini yığının her elemanına bağlı olduğundan yığın normalleştirmenin geri geçişi $m$ örneğin tamamını birbirine bağlar.
    1. Tek boyutlu bir yığın normalleştirme katmanının her $x_i$ girdisine göre skaler bir $L$ kaybının $\partial L / \partial x_i$ gradyanını elle türetin ve formülünüzden $\sum_{i=1}^m \partial L / \partial x_i = 0$ eşitliğinin özdeş olarak sağlandığını gösterin.
    1. Geri geçiş formülünüzü gerçekleştirin ve makine hassasiyetine kadar otomatik türevle eşleştiğini doğrulayın.

<!--en:47c258e3-->
[Tartışmalar](https://d2l.discourse.group/t/83)

<!--en:53204b95-->
[Tartışmalar](https://d2l.discourse.group/t/84)

<!--en:d0e38981-->
[Tartışmalar](https://d2l.discourse.group/t/330)

<!--en:035119cf-->
[Tartışmalar](https://d2l.discourse.group/t/18005)

<!--en:57d0028c-->
Normalleştirme Katmanları<br>**mini yığın standartlaştırması · ölçek değişmezliği ve kendi kendini dengeleyen öğrenme oranı · eğitim ve değerlendirme modları · LayerNorm ve GroupNorm**

<!--en:430c6eb6-->
::: {.slide title="Normalleştirilmemiş Ağların Öğrenme Oranları Neden Kırılgandır?"}

<!--en:d6899680-->
[Motivasyon ve Ölçek Kayması]{.kicker}

<!--en:1fb35e28-->
- **Sigmoid ve ReLU ölçek kayması:** LeNet $\eta = 0.1$ oranında takılır ($\approx 60\%$) ve yalnızca dar bir $3\times$ bantta ($\eta_0 \in [1, 3]$) eğitilebilir; NiN ve GoogLeNet $\eta_0 = 0.1$ oranında ıraksar.

<!--en:355c0085-->
- **İlkleme yalnızca adım 0'da geçerlidir:** Gradyan adımları ağırlıkları güncelledikten sonra etkin biçimde normalleştirilmedikçe katman aktivasyon ve gradyan ölçekleri birbirinden uzaklaşır.

<!--en:ab784ce0-->
::: {.slide title="Yığın Normalleştirme: Bir Mini Yığın Üzerinde Standartlaştırma"}

<!--en:6f14e397-->
[Matematiksel Formülasyon]{.kicker}

<!--en:ac889cd0-->
- **Mini yığın momentleri:** $\hat{\mu}_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m x_i$ ve $\hat{\sigma}^2_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m (x_i - \hat{\mu}_\mathcal{B})^2$ ($\epsilon = 10^{-5}$).

<!--en:b1a56146-->
- **Afin geri kazanım ($\gamma, \beta$):** Öznitelik başına öğrenilebilir ölçek (başlangıç değeri $1$) ve kaydırma (başlangıç değeri $0$) ifade gücünü korur.

<!--en:19d8c7d8-->
::: {.slide title="Somut Standartlaştırma ve BN Öncesi Ek Girdilerin Yok Oluşu"}

<!--en:b8b322d9-->
[Afin Kaymalara Değişmezlik]{.kicker}

<!--en:a24eef5e-->
- **Kayma ve ölçek değişmezliği:** $(2, 4, 6, 8)$, $(20, 40, 60, 80)$ ve $(102, 104, 106, 108)$ dizilerinin tümü $(-1.34, -0.45, 0.45, 1.34)$ değerlerine standartlaşır.

<!--en:e0ad67ea-->
- **BN öncesinde neden `bias=False` ayarlanır:** $x_i = \mathbf{w}^\top \mathbf{h}_i + b$ içinde $b$ ek girdisi $\hat{\mu}_\mathcal{B}$ ortalamasını $+b$ kadar kaydırır ve $x_i - \hat{\mu}_\mathcal{B}$ farkında özdeş olarak sadeleşir ($\partial L / \partial b = 0$).

<!--en:d718880e-->
::: {.slide title="Ölçek Değişmezliği ve Kendi Kendini Dengeleyen Öğrenme Oranları"}

<!--en:4fa35305-->
[Optimizasyon Kuramı]{.kicker}

<!--en:6234647c-->
- **Dik gradyanlar ($\mathbf{w}^\top \mathbf{g} = 0$):** Pisagor bağıntısıyla $\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$.

<!--en:27414d8a-->
- **Kendi kendini dengeleyen öğrenme oranı:** Büyük $\eta$, $\|\mathbf{w}\|$ normunu büyütür; bu da sonraki gradyanları otomatik olarak $1/\|\mathbf{w}\|$ oranında sönümler.

<!--en:1b3a4b35-->
::: {.slide title="Yoğun ve Evrişim Katmanlarında Yığın Normalleştirme"}

<!--en:80a97033-->
[Uzamsal Eşdeğişim]{.kicker}

<!--en:3bbb8e85-->
- **Yoğun katmanlar ($m \times d$):** Eksen `0` üzerinden toplar (öznitelik başına $m$ örnek, şekil $1 \times d$).

<!--en:c8cc1b00-->
- **Evrişim katmanları ($m$ örnek, $c$ kanal, $p \times q$ piksel):** Uzamsal ötelemeye eşdeğişimi korumak için yığın ve her iki uzamsal eksen üzerinden toplar (kanal başına $m \cdot p \cdot q$ değer, kanal başına tek istatistik; LeNet Conv1 içinde kanal başına $100{,}352$ değer).

<!--en:46d80023-->
::: {.slide title="Eğitim Modu, Tahmin Modu ve Hareketli Ortalamalar"}

<!--en:e2c40921-->
[İki Yürütme Modu]{.kicker}

<!--en:8111d88a-->
- **Eğitim ve değerlendirme ayrımı:** Eğitim canlı yığın istatistiklerini $(\hat{\mu}_\mathcal{B}, \hat{\sigma}^2_\mathcal{B})$ kullanır ve hareketli arabellekleri günceller; değerlendirme belirlenimci $N=1$ puanlaması için $(\hat{\mu}, \hat{\sigma}^2)$ tahminlerini dondurur.

<!--en:a923807b-->
- **Tuzak:** Çerçevelerin BatchNorm katmanları karıştırma ağırlığına `momentum` adını verir, ancak bazıları bunu $1-\rho$ (örneğin $0.1$) ve diğerleri $\rho$ (örneğin $0.9$) olarak tanımlar; bu yüzden varsayılanlar farklılaştığında açık değerler geçiririz.

<!--en:9a2c3acb-->
::: {.slide title="Yığın Normalleştirmeyi Sıfırdan Gerçekleştirme"}

<!--en:c8bf2621-->
[Sıfırdan Gerçekleştirim]{.kicker}

<!--en:16345209-->
`batch_norm` fonksiyonumuz `training` bayrağına göre dallanarak yoğun katmanlar için eksen `0`, evrişim katmanları için ise `(0, 2, 3)` (veya kanallar sonda düzeninde `(0, 1, 2)`) eksenleri üzerinden toplama yapar:

<!--en:9e945765-->
::: {.slide title="Durumlu BatchNorm Katmanını Gerçekleştirme"}

<!--en:e36546be-->
[Eğitilebilir Parametreler ve Hareketli Arabellekler]{.kicker}

<!--en:857d6950-->
`BatchNorm`, öğrenilebilir `gamma`, `beta` parametrelerini hareketli `moving_mean`, `moving_var` arabelleklerinden ayırır:

<!--en:4f9f2937-->
::: {.slide title="Çerçevenin Yerleşik Katmanına Karşı Doğrulama"}

<!--en:1b718c47-->
[Sayısal Doğrulama]{.kicker}

<!--en:bc7266f6-->
::: {.slide title="LeNet Modeline Yığın Normalleştirme Ekleme (BNLeNet)"}

<!--en:0854bfd4-->
[Özlü Gerçekleştirim]{.kicker}

<!--en:87676cc6-->
LeNet'in dört gizli sigmoid katmanından önce gelen BatchNorm, $61{,}706$ parametreye yalnızca $226$ parametre ekler:

<!--en:f9435a20-->
::: {.slide title="Kosinüs Azalması Hareketli İstatistikleri Neden Kararlı Kılar?"}

<!--en:224db193-->
[Çizelge ve Hareketli İstatistik Etkileşimi]{.kicker}

<!--en:e1d844af-->
$\eta_0 = 0.1$ tepe öğrenme oranında 10 dönem boyunca `CosineLeNet` ile `BNLeNet` modellerini karşılaştırmak hem daha hızlı yakınsamayı hem de öğrenme oranı azaltmasının yığın normalleştirme için neden vazgeçilmez olduğunu gösterir:

<!--en:9dc5b527-->
- **$\eta_0 = 0.1$ oranında anında yakınsama:** Yalın LeNet birkaç dönem şans seviyesinde (%10) takılır ve $\approx 60\%$ yakınında bitirirken `BNLeNet` dönem 1'de $70\%$ sınırını aşar ve **$\approx 88\%$** düzeyine ulaşır.

<!--en:d74675bf-->
- **Hareketli istatistik gecikmesini giderme:** Sabit $\eta = 0.1$ altında ağırlıklar sıçramayı sürdürürken hareketli ortalamalar $\sim 10$ adım geriden gelerek doğrulamada 10 puanlık düşüşlere yol açar. $\eta_t \to 0$ yumuşatması ağırlıkların durulmasını ve $(\hat{\mu}, \hat{\sigma}^2)$ tahminlerinin son ağa kilitlenmesini sağlar.

<!--en:993a9787-->
::: {.slide title="300 Kat Genişliğinde Kullanılabilir Öğrenme Oranı Bandı"}

<!--en:50374458-->
[Deneysel Ölçek Değişmezliği]{.kicker}

<!--en:bd00240a-->
10 dönem boyunca $\eta_0 \in \{0.03, 0.1, 0.3, 1, 3, 10\}$ tepe öğrenme oranlarını taramak kendi kendini dengeleyen ölçek değişmezliği tahminini doğrular:

<!--en:ee5c1d97-->
- **Normalleştirilmemiş LeNet ($3\times$ bant):** Yalnızca $\eta_0 \in [1, 3]$ çevresindeki dar pencerede başarılı olur ($84\text{--}87\%$); $1$ altında gradyanlar çok zayıftır, $10$ değerinde ise çalıştırmalar düzensizleşir veya şans seviyesinde takılır.

<!--en:3b88f3fe-->
- **Normalleştirilmiş `BNLeNet` ($300\times$ bant):** $0.03$ ile $10$ arasındaki **her** tepe oranda $\approx 85\%$ sınırını aşar ve $\eta_0 \ge 1$ için $\approx 91\%$ düzeyine ulaşır (daha yüksek oranlarda sınırlanmasının tek nedeni son doğrusal çıktı katmanının normalleştirilmemiş olmasıdır).

<!--en:85f544ff-->
::: {.slide title="Yığın İstatistikleri Çöktüğünde: Küçük Yığınlar ve Diziler"}

<!--en:cb93cc31-->
[Mini Yığın Bağlaşımının Sınırları]{.kicker}

<!--en:94305245-->
- **Mikro yığın çöküşü ($m \le 2$):** Yoğun bir katmanda $m=1$ iken $x_1 = \hat{\mu}_\mathcal{B} \implies \textrm{BN}(x_1) \equiv \beta$ (sıfır gradyan) olur. ImageNet üzerinde GPU başına 2 görüntüde BN ResNet-50 hatası $23.6\%$ düzeyinden **$34.7\%$** düzeyine fırlar.

<!--en:554f16a8-->
- **Eğitim–test kayması ve diziler:** Alanlar arası ince ayar sırasında hareketli istatistikler kayar ve nedensel otoregresif diziler belirteçler veya örnekler üzerinden toplama yapamaz.

<!--en:47f93a49-->
::: {.slide title="Katman, Grup ve Örnek Normalleştirme"}

<!--en:4de0874f-->
[Tek Örnekli Normalleştiriciler]{.kicker}

<!--en:1032c542-->
Alternatif her normalleştirici bire bir aynı $\gamma (x - \hat{\mu})/\sqrt{\hat{\sigma}^2 + \epsilon} + \beta$ formülünü uygular; ancak $(\hat{\mu}, \hat{\sigma}^2)$ istatistiklerini *kesin olarak her tekil örneğin kendi içinde* hesaplar ($N$ ekseni toplanmaz):

<!--en:e54f0cf6-->
- **Katman normalleştirme (LN):** Tek bir örnek içinde tüm kanallar/öznitelikler boyunca normalleştirir (Transformer ve ConvNeXt modellerinde her tekil belirteç veya piksel konumundaki $C$ kanal boyunca).

<!--en:e4885e2f-->
- **Grup normalleştirme (GN):** $C$ kanalı $G$ gruba böler (tipik olarak $G=32$) ve örnek başına $(C/G) \times H \times W$ üzerinden toplar.

<!--en:9a7d90b8-->
- **Örnek normalleştirme (IN):** Her tekil $(N, C)$ uzamsal haritayı $H \times W$ üzerinden normalleştiren $G = C$ uç durumudur.

<!--en:0da434fa-->
::: {.slide title="Grup Normalleştirme GPU Başına 2 Görüntüde Sabit Kalır"}

<!--en:9ea88d7b-->
[Yığın Boyutundan Bağımsızlık]{.kicker}

<!--en:c304e362-->
`GroupNorm` katmanını kod içinde ve ImageNet üzerinde doğrulamak tek örnekli normalleştiricilerin neden hareketli ortalamalara ihtiyaç duymadığını ve küçük yığın boyutlarında neden hiç bozulmadığını gösterir:

<!--en:2cfcf3f3-->
- **Tam tek örnek değişmezliği:** `gn(X[:1])` hesabı `gn(X)[:1]` ile bire bir aynı tensörü üretir (sıfır eğitim/değerlendirme ayrımı).

<!--en:6f56dd9b-->
- **ResNet-50 ImageNet ilk-1 hatası (Wu ve He, 2018):**
  - **GPU başına 32 görüntüde:** BatchNorm $23.6\%$ karşısında GroupNorm $24.1\%$ (BN mini yığın gürültüsü lehine $0.5\%$ fark).
  - **GPU başına 2 görüntüde:** BatchNorm **$34.7\%$** değerine fırlarken GroupNorm **$24.1\%$** düzeyinde değişmeden kalır.

<!--en:c4df3146-->
::: {.slide title="Normalleştiricisiz Ağlar ve Doğrudan Ağırlık Ölçekleme"}

<!--en:a43607cf-->
[Alternatif Ölçek Denetimi]{.kicker}

<!--en:5a3958a2-->
- **NFNet modelleri (Brock vd., 2021):** Filtre ağırlıklarını doğrudan standartlaştırır ve uyarlamalı gradyan kırpma ($\|\mathbf{G}_l\|_F / \|\mathbf{W}_l\|_F \le \lambda$) uygular.

<!--en:2eec1f98-->
- **Çıkarım:** Derinlik boyunca sinyal ölçeğini korumanın normalleştirmenin temel görevi olduğunu doğrular.

<!--en:bf7bbaf0-->
::: {.slide title="Kavram Kontrolü: Normalleştirme Eksenleri, Arabellekler ve Hatalar"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:aaceeb94-->
Bu üç somut normalleştirme problemini çözün:

<!--en:94b02109-->
1. **Ortalama başına eleman sayıları:** Bir evrişim katmanının $N = 16$ örneği, $C = 64$ kanalı ve $H \times W = 32 \times 32$ uzamsal konumu vardır. Tek bir $\hat{\mu}$ ortalaması hesaplamak için (a) 2B yığın normalleştirmede, (b) grup normalleştirmede ($G = 16$) ve (c) piksel bazlı kanal katman normalleştirmede (ConvNeXt içindeki gibi) kaç skaler aktivasyonun ortalaması alınır?

<!--en:06591bb6-->
2. **Eğitilebilir parametreler ve arabellekler:** 64 kanallı bir 2B yığın normalleştirme katmanı kaç eğitilebilir parametre ve kaç eğitilemez hareketli arabellek ekler?

<!--en:f668323d-->
3. **$N=1$ boyutunda eğitim modu:** Yoğun 1B yığın normalleştirmeli bir ağı $N=1$ yığın boyutuyla yanlışlıkla eğitim modunda değerlendirirseniz ne olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:92f01a3e-->
1. **(a) BatchNorm:** Şu eksenler üzerinden toplar: $(N, H, W) \implies 16 \cdot 32 \cdot 32 = 16{,}384$ eleman. **(b) GroupNorm($G=16$):** Şu eksenler üzerinden toplar: $(C/G, H, W) = (4, 32, 32) \implies 4{,}096$ eleman. **(c) Piksel bazlı LayerNorm:** Şu eksen üzerinden toplar: $C \implies 64$ eleman.

<!--en:bd9a94bf-->
2. **128 eğitilebilir parametre** ($\gamma, \beta \in \mathbb{R}^{64}$) ve **128 eğitilemez arabellek** (`moving_mean`, `moving_var` $\in \mathbb{R}^{64}$).

<!--en:c9a2bc81-->
3. Her öznitelik kendi ortalamasına eşit olur ($x_1 - \hat{\mu}_\mathcal{B} = 0$); böylece normalleştirilmiş her katman girdi görüntüsünden bağımsız olarak sabit $\beta$ çıktısı üretir (veya çerçevede `ValueError` hatası verir).

<!--en:af89cf6a-->
::: {.slide title="Özet: Normalleştirme Katmanları Üzerine Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:d137458d-->
- **BatchNorm (BN):** Her $C$ kanalı için $(N, H, W)$ üzerinden toplar; değerlendirmede $(\hat{\mu}, \hat{\sigma}^2)$ hareketli istatistiklerini kullanır ve evrişim ağırlıklarına katlanır ($N \ge 16$).

<!--en:4914ee94-->
- **GroupNorm (GN, $G=32$):** Her $N$ örneği için $(C/G, H, W)$ üzerinden toplar; algılama ve bölütleme için yığın boyutundan bağımsızdır ($N=1\text{--}2$).

<!--en:94e5df68-->
- **Piksel bazlı LN ve InstanceNorm:** LN belirteç/piksel başına $(C,)$ üzerinden toplar (ViT, ConvNeXt); IN kanal başına $(H, W)$ üzerinden toplar (stil aktarımı).

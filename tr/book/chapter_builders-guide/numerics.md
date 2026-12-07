<!--en:e2043a49-->
# Sayısal Biçimler

<!--en:ccc19a83-->
Şimdiye kadar modellerimizdeki her tensör, sinir ağlarının gerçekten bu kadar çok bite ihtiyaç duyup duymadığını sorgulamadan 32 bit kayan nokta (fp32) kullandı. Bit genişliğini yarıya indirmek hem bellekte hem de işleme hızında anında karşılığını verir: bu bölüm boyunca izlediğimiz 8 milyar parametreli model, ağırlıkları için 32 bit hassasiyette 32 GB yer kaplarken 16 bitte yalnızca 16 GB yer kaplar ve modern GPU'lar 16 bit matris çarpımlarını 32 bit olanlardan en az iki kat hızlı yürütür. 16 bitte eğitim yapıp yine de aynı modeli elde edebilir miyiz?

<!--en:389dab82-->
Doğrudan saf bir yaklaşımla hayır. On altı bitlik biçimler belirgin ölçüde daha kabadır ve çalışma anı hatası üretmeyen iki sessiz başarısızlık kipine kapı açar. fp16 biçiminde $300^2$ daha şimdiden `inf` değerine taşarak eğitimi `inf` ve NaN değerleriyle doldurur. bf16 biçiminde ise $1$ değerindeki bir ağırlığa $0.001$ eklemek tekrar $1$ değerine yuvarlanır ve gradyanlar sağlıklı görünse bile öğrenmeyi sessizce durdurur.

<!--en:facb2fdc-->
Bu bölüm her iki tuzaktan da kaçınarak 16 bitte nasıl güvenilir biçimde eğitim yapılacağını gösterir. Her tensör bir *veri tipi* (sayısal biçimi, *dtype*) taşır ve her biçim *dinamik aralık* (temsil edilebilir sayıların ne kadar büyük veya küçük olabileceği) ile *hassasiyet* (komşu sayıların ne kadar ince aralıklarla yerleştiği) arasında bir ödünleşim kurar. *Karma hassasiyetli eğitim*, çok küçük gradyan güncellemelerinin aslına uygun biçimde birikmesi için ağırlıkların bir fp32 ana kopyasını tutarken maliyetli matris çarpımlarını 16 bitte yürütür ve aktivasyonları 16 bitte saklar; fp16 kullanıldığında küçük gradyanların alt taşmayla sıfıra düşmemesi için bunu *kayıp ölçekleme* ile eşleştirir. :numref:`sec_parameters` parametre başına bayt sayısını hesaplamıştı; burada ise sayı başına bayt miktarını denetliyoruz. İkinci alt bölüm (veri tipi yükseltme ve model tip dönüşümü) hızlıca göz gezdirebileceğiniz pratik başvuru malzemesidir. Tüm örnekler CPU veya GPU üzerinde çalışır; gerçek 16 bit hızlanmaları ise :numref:`sec_use_gpu` içinde ölçtüğümüz GPU matris birimlerini gerektirir.

<!--en:a88f1a64-->
## Kayan Nokta Biçimleri

<!--en:86cc19a8-->
### Aralık ve Hassasiyet

<!--en:cadfff4a-->
Yalnızca 300 sayısının karesini her iki 16 bit biçiminde almak, düşük hassasiyetin sorun çıkarabileceği iki ayrı yolu gözler önüne serer (normalleştirilmemiş bir logitin veya ara varyans toplamının bu büyüklüğe kolayca ulaşabildiği bir sinir ağında 300 hiç de sıra dışı bir değer değildir):

<!--en:1b3a70ab-->
MXNet, bf16 biçimini yalnızca kısmen destekler ve bf16 ağırlıklarını eğitemez; bu nedenle burada fp16 ile çalışıyor ve 300 sayısının karesini yalnızca fp16 içinde alıyoruz. bf16 biçiminde sonuç 90112 olurdu.

<!--en:03799ea0-->
fp16 (*yarı hassasiyet*) biçiminde en büyük sonlu değer yalnızca 65504 olduğundan $300^2$ doğrudan `inf` değerine taşar. bf16 (*brain floating point*) biçiminde ise sonuç sonlu kalır (90000 yerine 90112), ancak daha üçüncü anlamlı basamakta yuvarlama hatasına uğrar. Her iki biçim de 16 bite sığar; yalnızca bu bitleri farklı biçimde bölüştürür. Her normal kayan nokta sayısı bir $s$ işaret biti, bir $e$ üssü ve $f \in [0, 1)$ kesrini kodlayan $t$ bitlik bir mantis saklayarak şu değeri temsil eder:

<!--en:1bde83c0-->
Üs bitleri dinamik aralığı (biçimin temsil edebileceği en büyük ve en küçük $|x|$ büyüklüklerini) belirlerken mantis bitleri bağıl hassasiyeti belirler: $1$ ile $2$ arasındaki komşu sayılar birbirinden $2^{-t}$ uzaklıkta, $2^e$ ile $2^{e+1}$ arasındakiler ise $2^{e-t}$ uzaklıkta durarak ölçekler boyunca tekdüze bağıl aralığı korur. Birlikte çalıştığımız üç biçim bitlerini şu şekilde ayırır:

<!--en:1aa87e21-->
| biçim | işaret | üs | mantis |

<!--en:c0692661-->
| fp32   | 1    | 8        | 23       |

<!--en:43191e09-->
| bf16   | 1    | 8        | 7        |

<!--en:3201724b-->
| fp16   | 1    | 5        | 10       |

<!--en:d29aceba-->
Ödünleşime hemen dikkat edin. bf16, fp32 biçiminin 8 üs bitinin tamamını korurken mantisi 7 bite indirerek daha kaba çözünürlükte fp32 biçiminin tam dinamik aralığını sunar. fp16 ise tam tersini yaparak 10 mantis bitini korur ama yalnızca 5 üs biti ayırır: daha ince yerel adımlar, çok daha dar aralık. Yukarıdaki her iki çıktıyı da elle doğrulayabiliriz: 5 üs bitiyle $e$ değeri $[-14, 15]$ aralığını tarar ve fp16 biçimini $2^{15}(2 - 2^{-10}) = 65504$ ile sınırlar. 7 mantis bitiyle $2^{16}$ ile $2^{17}$ arasındaki bf16 değerleri $2^9 = 512$ aralıklıdır; dolayısıyla 90000 sayısı $175 \cdot 512 = 89600$ ile $176 \cdot 512 = 90112$ arasına düşer ve daha yakın olan 90112 değerine yuvarlanır.

<!--en:149abb7b-->
:numref:`fig_bg_float-formats` bu bit bütçelerini yan yana görselleştirir (IEEE kayan nokta aritmetiğinin daha derin bir incelemesi için bkz. :numref:`sec_mdl-numerical-stability-conditioning`).

<!--en:69f19240-->
![Tablodaki biçimlerin işaret bitinde hizalanmış bit yerleşimleri; daha uzun çubuk daha fazla bit demektir: bf16, fp32 biçiminin 8 bitlik üssünü korur; fp16 ile bf16 ise aynı 16 biti zıt biçimlerde bölüştürür.](../img/bg-float-formats.svg)

<!--en:0b37d631-->
Her biçimin tam sayısal sınırlarını üç alana odaklanarak `finfo` aracılığıyla sorgulayabiliriz: `max` (en büyük sonlu değer), `tiny` (en küçük pozitif *normal* değer) ve `eps` (1 sayısının hemen üzerindeki $2^{-t}$ aralığı). Üssün tabanına ulaştığı `tiny` değerinin altında biçim, sıfıra kadar eşit aralıklı *alt normal* sayılar üzerinden kademeli olarak çözünürlük kaybeder: fp16 biçiminde bunlar $2^{-24}$ katlarıdır; dolayısıyla $3 \times 10^{-5}$ civarındaki bir değer hâlâ 9 anlamlı biti korurken $10^{-7}$ civarındaki bir değer yalnızca tek bir bit tutabilir.

<!--en:8f3901aa-->
`mnp.finfo`, en küçük normal değere `tiny` yerine `smallest_normal` adını verir. Hücrenin dışarıda bıraktığı bf16 için bu üç sayı `max` $3.39 \times 10^{38}$, `tiny` $1.18 \times 10^{-38}$ ve `eps` $2^{-7} \approx 0.0078$ değerleridir.

<!--en:b1df3d91-->
TensorFlow'un bf16 için kendine ait bir `finfo` fonksiyonu yoktur. Bu sayılar, TensorFlow'un kullandığı bf16 tipini tanımlayan küçük paket olan `ml_dtypes` içinden gelir.

<!--en:41b1e754-->
bf16, fp32 biçiminin 8 bitlik üssünü paylaştığı için fp32 biçiminin `tiny` değeriyle bire bir eşleşir ve `max` değerine çok yaklaşır; $0.0078$ olan `eps` değeri ise iki ila üç ondalık basamak hassasiyet sağlar. fp16 üç ila dört ondalık basamağı ayırt eder, ancak 65504 üzerinde taşar, $6.1 \times 10^{-5}$ altında alt normal sayılara kayar ve $2^{-24} \approx 6.0 \times 10^{-8}$ altındaki hiçbir pozitif değeri temsil edemez. Hangi eksiklik derin öğrenmeye daha çok zarar verir? Aktivasyonlar ve gradyanlar rutin olarak birçok büyüklük mertebesine yayılır; aralığın tükenmesi sayıları yıkıcı biçimde `inf` veya sıfıra çevirirken biraz daha kaba hassasiyet yalnızca hafif bir yuvarlama gürültüsü ekler. Bu yüzden bf16 modern donanımda varsayılan 16 bit eğitim biçimi haline geldi; fp16 ise ağırlıklı olarak daha eski GPU'lara ve çıkarıma kaldı.

<!--en:b1be5b05-->
### Küçük Güncellemelerin Yuvarlanması

<!--en:89914b9b-->
bf16 biçiminin kaba aralığının *gerçekten* zarar verdiği yer parametre güncellemeleridir. Tek bir gradyan inişi adımı bir ağırlığı $\eta g$ kadar, çoğu zaman ağırlık büyüklüğünün $10^{-3}$ katı veya daha azı kadar kaydırır. En yakına yuvarlama altında yerel aralığın yarısından küçük her adım tamamen yok olur. Aşağıda her biçimde $1$ değerindeki bir ağırlığa $10^{-3}$ ve $10^{-4}$ ekliyoruz:

<!--en:a6e8a227-->
Hücrenin dışarıda bıraktığı bf16 için her iki toplam da `1.0000000` çıkar.

<!--en:cfd77475-->
fp32 biçiminde her iki artış da temiz biçimde işlenir. 1 yakınındaki aralığı $2^{-7} \approx 0.0078$ olan bf16 biçiminde ikisi de doğrudan 1 değerine geri yuvarlanarak ağırlığı tamamen donmuş bırakır. fp16 biçiminde (aralık $2^{-10} \approx 0.00098$) $10^{-3}$ adımı (tek bir ızgara adımına yuvarlanarak) korunurken $10^{-4}$ kaybolur. :numref:`fig_bg_update-swamping` her iki ızgarayı tek ölçekte çizer: bir güncelleme yalnızca ağırlığı yarım ızgara aralığından daha uzağa taşırsa kayda geçer. Bu nedenle ağırlıkları doğrudan 16 bitte saklamak her gradyan doğru olsa bile optimizasyonu durdurabilir; eğitimde ana ağırlıkların fp32 biçiminde tutulmasının nedeni budur.

<!--en:4b821142-->
![1 değerindeki bir ağırlığın yakınında aynı ölçekte çizilmiş bf16 ızgarası (üst panel) ve fp16 ızgarası (alt panel). Taralı aralık tekrar 1 değerine yuvarlanan değerleri tutar; her iki yana yarım ızgara aralığı kadar uzanır ve 1 altındaki aralık 1 üzerindeki aralığın yarısıdır. bf16 biçiminde $1 + 10^{-3}$ güncellemesi bu aralığın içinde kalır ve kaybolur. fp16 biçiminde ise dışarıda kalır ve bir sonraki ızgara noktası olan $1 + 2^{-10}$ değerine yuvarlanır.](../img/bg-update-swamping.svg)

<!--en:5ed0c3f8-->
## Veri Tipi Yükseltme ve Model Tip Dönüşümü

<!--en:e2b34395-->
### Yükseltme

<!--en:c3d1eb2d-->
Bir ifade uyuşmayan işlenenleri birleştirdiğinde hangi veri tipi ortaya çıkar? Bir fp16 tensörünü bir fp32 tensörüyle, bir Python kayan nokta sayısıyla ve bir tamsayı tensörüyle toplamayı sınıyoruz:

<!--en:631308e1-->
İki kayan nokta tensörünü birleştirmek daha geniş biçime yükseltir (ve fp16 + bf16 işlemi fp32 biçimine yükselir); dolayısıyla araya karışan tek bir fp32 tensörü sonraki tüm 16 bitlik hesaplamayı sessizce fp32 biçimine yükseltir. Python kayan nokta sabitleri ve tamsayı tensörleri ise kayan nokta tensörlerini yükseltmez.

<!--en:1653e4aa-->
TensorFlow hiçbir zaman tensör veri tipleri arasında yükseltme yapmaz: fp16 ile fp32 biçimlerini birleştirmek, `tf.cast` ile açıkça dönüştürülmediği sürece `InvalidArgumentError` üretir.

<!--en:cb7a9569-->
### Model Tipini Dönüştürme

<!--en:67db367f-->
Parametreler yalnızca birer tensör olduğundan tüm bir modeli 16 bite dönüştürebiliriz. Bu bölüm boyunca :numref:`sec_mlp-implementation` içindeki Fashion-MNIST MLP modelimizi kullanıyoruz: 784 girdi, 256 birimli bir ReLU gizli katmanı ve 10 çıktı; $\mathcal{N}(0, 0.01^2)$ ağırlıkları ve sıfır ek girdilerle (fp32 biçiminde 814 120 bayt yer kaplayan 203 530 parametre).

<!--en:78dbf419-->
`net.cast('float16')` blok ağacındaki tüm parametrelerin tipini dönüştürür; girdilerin de eşleşecek biçimde dönüştürülmesi gerekir.

<!--en:b5cae599-->
`net.to(dtype)` (veya `net.bfloat16()`) tüm parametrelerin ve tamponların tipini dönüştürür; katmanlar veri tipi ağırlıklarıyla eşleşmeyen girdileri reddeder.

<!--en:746729d6-->
Kurulumda `dtype='bfloat16'` vermek her Keras katmanında hem `variable_dtype` hem de `compute_dtype` ayarını yapar ve çağrı sırasında girdileri otomatik olarak dönüştürür.

<!--en:0ffd0454-->
Flax NNX katmanları saklama tipini (`param_dtype`, varsayılan fp32) hesaplama tipinden (`dtype`) ayırır. `nnx.Param` üzerinde `.astype(jnp.bfloat16)` eşlemesi yapmak saklanan ağırlıkların tipini dönüştürür.

<!--en:2712a7d2-->
Tip dönüşümü parametre belleğini anında yarıya indirir; ancak 16 bitlik bir modelin fp32 girdisini otomatik olarak dönüştürüp dönüştürmeyeceği ya da veri tipi uyuşmazlığını reddedip etmeyeceği çerçeveden çerçeveye değişir.

<!--en:1e386f60-->
*Çıkarım* için eğitilmiş bir modeli 16 bite dönüştürmek ağırlık bellek ayak izini hemen yarıya indirir (görev doğruluğunun korunduğunu doğrulamak kaydıyla). Ancak *eğitim* için saf 16 bit ağırlıklar az önce gördüğümüz küçük güncelleme yuvarlanması tuzağına doğrudan yakalanır; bunu aşağıda deneysel olarak da doğruluyoruz.

<!--en:cc92e612-->
## Karma Hassasiyetli Eğitim

<!--en:edcc5a6f-->
### Ana Ağırlıklar ve 16 Bit Hesaplama

<!--en:b73cffcb-->
Görünüşte bir ikilemle karşı karşıyayız: güvenilir ağırlık güncellemeleri 32 bit saklama isterken donanım hızlanmaları 16 bit aritmetiktedir. *Karma hassasiyetli eğitim* :cite:`Micikevicius.Narang.Alben.ea.2018`, parametre saklamayı hesaplamadan ayırarak bu gerilimi çözer. Her küçük güncellemenin temiz biçimde birikmesi için fp32 *ana ağırlıkları* tutar, ileri ve geri geçişlerin yoğun hesaplama gerektiren matris çarpımları ile aktivasyonları için bunları 16 bite dönüştürür ve kayıp gibi duyarlı indirgemeleri fp32 biçiminde tutarız. :numref:`fig_bg_amp-loop` tek bir eğitim adımını özetler.

<!--en:5dd1d066-->
![Karma hassasiyetli eğitimin bir adımı: fp32 ana ağırlıkları ileri geçiş için bf16 biçimine dönüştürülür ve bf16 aktivasyonları üretir; kayıp fp32 biçiminde hesaplanır; geri geçiş gradyanları üretir ve optimize edici bunları fp32 ana ağırlıklarına uygular. fp16 kullanıldığında kayıp geri geçişten önce yukarı ölçeklenir ve gradyanlar güncellemeden önce tekrar aşağı ölçeklenir.](../img/bg-amp-loop.svg)

<!--en:b02a9f42-->
Ağı fp16 biçimine dönüştürüyor (`net.cast('float16')`) ve optimize edicinin içeride fp32 ana ağırlıklarını tutması için ona `multi_precision=True` argümanını veriyoruz.

<!--en:d7722fe6-->
`torch.autocast`, parametreleri fp32 biçiminde bırakır ve indirgemeler ile kayıpları fp32 içinde tutarken uygun işlemleri (matris çarpımları, evrişimler) otomatik olarak 16 bite dönüştürür.

<!--en:26e4ff12-->
`'mixed_bfloat16'` genel politikası altında bir model kurmak, her katmana fp32 `variable_dtype` ve bf16 `compute_dtype` verir.

<!--en:36fb72b5-->
NNX katmanlarını (`param_dtype` ayarını fp32 varsayılanında bırakarak) `dtype=jnp.bfloat16` ile kurmak, fp32 ana ağırlıklarını saklar ve ileri geçişleri bf16 biçiminde hesaplar.

<!--en:14102884-->
### fp32 ve 16 Bit Biçimlerinde Eğitim

<!--en:2e2724c9-->
16 bit aritmetik optimizasyonu ne ölçüde etkiler ve fp32 ana kopyasını bıraktığımızda ne ters gider? Aşağıda MLP modelimizi 256 görüntülük Fashion-MNIST mini yığınları üzerinde düz SGD ile üç kez eğitiyoruz: tam fp32, saf bf16 ağırlıkları (fp32 ana kopyası olmadan) ve karma hassasiyet. Üç çalıştırmanın tamamı özdeş rastgele ağırlıklardan başlar ve bire bir aynı mini yığınları aynı sırayla tüketir.

<!--en:0f6313cc-->
Öğrenme oranına dikkat edin: $\eta = 0.01$ (:numref:`sec_mlp-implementation` içinde kullanılan oranın onda biri) seçiyor ve 1000 adım (yaklaşık dört dönem) çalıştırıyoruz. Yuvarlama çözümlememiz $\eta$ değerinin neden bu kadar çarpıcı bir etki yarattığını açıklar: bir $\eta g$ güncellemesi yerel bf16 ızgara aralığının yarısının altına düştüğü anda kaybolur; dolayısıyla daha küçük bir öğrenme oranı daha fazla güncellemeyi yitirir. Küçük öğrenme oranı yapay bir kurgu değildir. Her gerçek eğitim çalıştırması, öğrenme oranı sönümlendiğinde bu düzeye ulaşır. Eğitimden hemen önce iki öğrenme oranının her birinde ne kadar kayıp yaşandığını ölçeceğiz.

<!--en:15c4aa5e-->
Eğitim mini yığınları ve 1024 görüntülük bir doğrulama dilimi belleğe önceden yüklenmişken `train`, $\eta = 0.01$ oranında $1{,}000$ SGD adımı çalıştırır ve adım başına kayıplarla birlikte son doğrulama doğruluğunu döndürür:

<!--en:630d971c-->
`train` içindeki bir gerçekleştirim ayrıntısı, hassasiyetten bağımsız olarak iyi bir sistem alışkanlığıdır: adım başına kayıp tensörlerini döngü boyunca aygıt üzerinde tutup yalnızca en sonda tek seferde Python kayan nokta sayılarına dönüştürerek her adımda CPU–GPU eşzamanlama duraksamasından kaçınırız (:numref:`sec_use_gpu`).

<!--en:826ab51d-->
MXNet doğrudan bf16 ağırlıklarını eğitemediği için `bf16_round` her adımdan sonra fp32 ağırlıklarını bf16 biçiminin 7 bitlik mantisine yuvarlarken, karma hassasiyet çalıştırması `multi_precision=True` ile fp16 kullanır.

<!--en:3c56a48e-->
Eğitimden önce ilk mini yığın üzerinde yuvarlama savını kontrol ediyoruz. İlkleme anındaki sıfırdan farklı ilk katman $\eta g$ güncellemelerinin hangi kesri $\eta = 0.01$ ve $\eta = 0.1$ değerlerinde bf16 saklamasında yuvarlanarak silinir ve kaybolan güncellemeler toplam güncelleme büyüklüğünün ne kadarlık payını taşır?

<!--en:e3227b36-->
$\eta = 0.01$ değerinde her on güncellemeden yaklaşık dokuzu yuvarlanarak silinir ve bunlar toplam güncelleme büyüklüğünün (çıktıdaki "mass" değeri) yaklaşık beşte dördünü taşır: gradyan adımının büyük bölümü ağırlıklara hiç ulaşmaz. $\eta = 0.1$ değerinde güncellemelerin yaklaşık yarısı yine kaybolur, ancak bunlar küçük olanlardır ve büyüklüğün yalnızca yaklaşık %15'ini taşır. Böylece adımın çoğu hedefe ulaşır ve öğrenme oranı küçülene kadar bu başarısızlık gizli kalır. Şimdi üç türevin tamamını $\eta = 0.01$ ile eğitiyoruz.

<!--en:a0e135f0-->
fp32 ve karma hassasiyet kayıp eğrileri neredeyse üst üste oturur ve doğrulama doğrulukları yaklaşık bir yüzde puanı içinde eşleşir. Buna karşılık saf bf16 ağırlıkları daha ilk yüz adım içinde geriye düşer: 1000 adım sonunda kaybı 0.85 yerine ancak yaklaşık 1.15 düzeyine iner, doğrulama doğruluğu ise %68 karşısında yaklaşık %64 düzeyinde geride kalır. Tıpkı skaler deneyimizin öngördüğü gibi, ağırlıkları doğrudan bf16 biçiminde saklamak ilk katman güncellemelerinin çoğunu yuvarlayıp yok ederken karma hassasiyet bunları fp32 ana ağırlıklarına temiz biçimde uygular. Üç çalıştırmanın hiçbiri yakınsayana dek eğitilmez; önemli olan özdeş veri ve adım sayıları üzerindeki bire bir adil karşılaştırmadır.

<!--en:24829a89-->
Karma hassasiyetin bize ne kazandırdığı ve ne kazandırmadığı konusunda iki önemli çekinceye dikkat edin. Birincisi, CPU üzerindeki küçücük bir MLP'de gerçek süre hızlanması görmeyiz; 16 bit hızlanmaları büyük matris çarpımları üzerinde çalışan özel GPU tensör çekirdeklerinden gelir ve bunu :numref:`subsec_async_dispatch` içinde kıyaslıyoruz. İkincisi, ana ağırlıklar ve optimize edici momentleri fp32 biçiminde kaldığı için karma hassasiyet :numref:`sec_parameters` içindeki parametre başına durağan bellek tabanını *küçültmez*. Girişteki 16 GB ayak izi, *çıkarım* için dönüştürülmüş bir 8B model için geçerlidir; *eğitim* sırasında karma hassasiyet, aktivasyon belleğinden (saklanan 16 bit aktivasyonları yarıya indirerek) ve matris çarpımı süresinden tasarruf sağlar.

<!--en:734dcac4-->
MXNet'te yukarıdaki karma hassasiyet çalıştırması bf16 yerine fp16 ile hesaplama yaptı ve kayıp ölçekleme olmadan eğitildi. Bir sonraki alt bölüm fp16 biçiminin bu ağın gradyanlarına ne yaptığını ölçer ve ölçeklemenin ne zaman gerektiğini açıklar.

<!--en:f22f8c6a-->
### fp16 İçin Kayıp Ölçekleme

<!--en:d25bafc9-->
bf16 ile ana ağırlıklar tarifi tamamlar. Ancak fp16 ile dar üs aralığı alt uçta ikinci bir tehlike yaratır: küçük gradyanlar *alt taşmaya* uğrar. $2^{-14} \approx 6.1 \times 10^{-5}$ altındaki büyüklükler alt normal sayılara düşerek anlamlı bitlerini kaybeder ve en küçük alt normal sayının yarısının ($\approx 3 \times 10^{-8}$) altındaki her değer doğrudan sıfıra yuvarlanır. $10^{-8}$ büyüklüğündeki bir gradyan fp16 içinde yok olur; oysa onu $2^{16}$ ile çarpmak güvenli biçimde normal aralığa çıkarır:

<!--en:ca471153-->
Uygulamada çok küçük gradyanlar ne kadar yaygındır? Aşağıda ilk mini yığın üzerinde MLP modelimizin ilk katman fp32 gradyanlarını hesaplıyor ve hem ölçeklenmemiş durumda hem de $2^{16}$ ile ölçeklendiğinde sıfırdan farklı elemanların hangi kesrinin fp16 biçiminin alt normal veya sıfır bölgelerine düştüğünü ölçüyoruz:

<!--en:216f4fab-->
Sıfırdan farklı ilk katman gradyanlarının yaklaşık üçte biri fp16 biçiminin alt normal aralığına düşer ve yaklaşık binde ikisi tamamen sıfıra alt taşar. Bu küçük MLP üzerinde yalnızca en küçük elemanlar kaybolduğu için etki hafiftir; hatta fp16 biçiminin tamamen çöktüğü ve kayıp ölçeklemenin onu kurtardığı küçük bir oyuncak model kurmak bile zordur. Şiddetli alt taşma, kayıpların çok sayıda belirteç veya piksel üzerinden ortalandığı ve gradyanların onlarca katman boyunca sönümlendiği büyük ve derin modelleri vurur: :citet:`Micikevicius.Narang.Alben.ea.2018`, birkaç ImageNet sınıflandırıcısı ölçeklenmemiş fp16 içinde sorunsuz eğitilirken bir nesne algılayıcının ıraksadığını ve büyük bir yinelemeli dil modelinin ancak kayıp ölçekleme etkinleştirildiğinde fp32 doğruluğunu yakaladığını buldu.

<!--en:b7601f70-->
Gradyanları $2^{16}$ ile çarpmak fp16 biçiminin 65504 taşma tavanının rahatça altında kalırken alt normal elemanların tamamını ortadan kaldırır. *Kayıp ölçeklemenin* özü budur: geri geçişten önce skaler kaybı büyük bir $S$ sabitiyle çarpın. Türev almanın doğrusallığı gereği her ara gradyan geri yayılım sırasında $S$ çarpanıyla yukarı kayar. Optimize edici adımından önce, çok küçük değerlerin aslına uygun temsil edildiği fp32 biçiminde gradyanları tekrar $S$ değerine bölün; böylece matematiksel parametre güncellemesi hiç değişmezken ara fp16 gradyanları alt taşma bölgesinin dışında tutulur.

<!--en:03953dc7-->
$S$ çarpanını durağan seçmek kırılgandır: çok küçük seçilirse gradyanlar alt taşar, çok büyük seçilirse büyük gradyanlar `inf` değerine taşar. *Dinamik kayıp ölçekleme* bu seçimi otomatikleştirir: büyük bir $S$ ile başlayın, her adımda gradyanları inceleyin ve bir `inf` veya NaN göründüğünde optimize edici güncellemesini atlayıp $S$ değerini yarıya indirin; temiz geçen bir adım serisinden sonra fp16 aralığının üst sınırına yakın kalmak için $S$ değerini iki katına çıkarın. :numref:`fig_bg_loss-scaling` bu döngünün bir adımını gösterir.

<!--en:a1d50e83-->
![Dinamik kayıp ölçeklemenin bir adımı. Kayıp $S$ ile çarpılır, geri geçiş fp16 içinde çalışır ve gradyanlar fp32 içinde $S$ değerine bölünür. Tümü sonluysa optimize edici adımını atar ve böyle bir adım serisinden sonra $S$ iki katına çıkar. Herhangi biri `inf` veya NaN ise adım atlanır ve $S$ yarıya indirilir.](../img/bg-loss-scaling.svg)

<!--en:ecadaad3-->
Gluon'un `Trainer` sınıfı otomatik bir kayıp ölçekleyici sunmaz; fp16 içinde eğitim yapıyorsanız geri geçişten önce kaybı $S$ ile çarpın ve optimize edici güncellemesinden önce gradyanları $S$ değerine bölün.

<!--en:e7b1f7ed-->
Optax otomatik bir kayıp ölçekleyici sunmaz (JAX öncelikle yerel bf16 destekli TPU'ları ve modern GPU'ları hedefler); fp16 içinde eğitim yapıyorsanız geri geçişten önce kaybı $S$ ile çarpın ve optimize edici güncellemesinden önce gradyanları $S$ değerine bölün.

<!--en:06e204d0-->
`torch.amp.GradScaler`, fp16 `autocast` ile dinamik kayıp ölçeklemeyi otomatikleştirir:

<!--en:47632e7d-->
`tf.keras.mixed_precision.LossScaleOptimizer`, bir optimize ediciyi sararak
`'mixed_float16'` altında kaybı ölçekler ve gradyanların ölçeğini geri alıp kontrol eder:

<!--en:e2449b05-->
Sonuç olarak yerel bf16 desteği bulunan modern donanımda (güncel GPU'lar, TPU'lar ve sunucu CPU'ları) kayıp ölçeklemesiz bf16 karma hassasiyet standart tariftir; dinamik kayıp ölçeklemeli fp16 ise daha eski GPU'larda vazgeçilmez olmayı sürdürür.

<!--en:b84ad983-->
Son bir donanım özelliği, hiçbir tensör veri tipini değiştirmeden fp32 modellerini hızlandırır. NVIDIA'nın Ampere mimarisinden başlayarak fp32 matris çarpımları tensör çekirdekleri üzerinde *tf32* kipinde çalışabilir: girdiler fp32 biçiminin 8 bitlik üssünü korurken fp16 biçiminin 10 bitlik mantisine budanır ve iç çarpımlar tam fp32 içinde biriktirilir; bu da katı fp32 sonuçlarıyla üç veya dört anlamlı basamakta eşleşirken kayda değer hızlanma sağlar.

<!--en:28a4867a-->
MXNet desteklenen GPU'larda tf32 kipini varsayılan olarak etkinleştirir (`NVIDIA_TF32_OVERRIDE=0` ile denetlenir).

<!--en:94513602-->
TensorFlow desteklenen GPU'larda tf32 kipini varsayılan olarak etkinleştirir (`tf.config.experimental.enable_tensor_float_32_execution(False)` ile denetlenir).

<!--en:19618544-->
JAX desteklenen GPU'larda tf32 kipini varsayılan olarak etkinleştirir (`jax.default_matmul_precision('float32')` ile denetlenir).

<!--en:c220008e-->
PyTorch varsayılan olarak katı fp32 matris çarpımlarını kullanır; `torch.set_float32_matmul_precision('high')` (:numref:`sec_use_gpu`) tf32 kipini etkinleştirir.

<!--en:c276086f-->
## Sayısal Başarısızlık Kipleri

<!--en:eee5ba43-->
16 bitlik koddaki sayısal hataların büyük çoğunluğunu üç somut tehlike açıklar: akışın ilerisinde NaN olarak yüzeye çıkan erken bir taşma, son logaritma onu küçültemeden patlayan kaydırılmamış bir üstel ifade ve tekil terimler biriktiricinin yuvarlama eşiğinin altına düştüğünde büyümeyi durduran uzun bir indirgeme toplamı.

<!--en:36f7cf6d-->
### Taşmadan NaN Değerine

<!--en:53cc5294-->
NaN kaybı nadiren kök nedendir: çoğunlukla daha önce gerçekleşen bir `inf` taşmasının artçısıdır, çünkü `inf - inf` veya `inf / inf` gibi belirsiz aritmetik işlemler NaN üretir:

<!--en:2bc98b26-->
Bu ilk taşma, NaN henüz kayba ulaşmadan katmanlarca geride meydana gelebilir ve tek bir parametre güncellemesi bir kez NaN taşıdığında izleyen tüm adımlar zehirlenir. Kayıp ne zaman NaN değerine dönerse, öğrenme oranını veya mimariyi suçlamadan önce değer aralıklarını kontrol edin (herhangi bir işlem fp16 içinde 65504 tavanına yakın çalışıyor mu?).

<!--en:226bcd8d-->
Hata ayıklama sırasında `inf` veya NaN üreten ilk işlemde anında durmak için `tf.debugging.enable_check_numerics()` çağrısını etkinleştirin.

<!--en:df7541ec-->
Hata ayıklama sırasında `inf` veya NaN üreten ilk işlemde anında durmak için `jax.config.update('jax_debug_nans', True)` ayarını etkinleştirin.

<!--en:d01706d3-->
### Log-Sum-Exp

<!--en:16493783-->
Softmax çapraz entropisi $\log \sum_i \exp(x_i)$ hesabını gerektirir. Bu ifadeyi doğrudan olduğu gibi hesaplamak, nihai yanıt küçük olduğunda bile fp16 biçiminde taşar:

<!--en:69bb28de-->
Gerçek yanıt mütevazı bir 12.4 olsa da $e^{12} \approx 163{,}000$ ara terimi fp16 biçiminin 65504 sınırını kolayca aşar. Çözüm, :numref:`subsec_softmax-implementation-revisited` içinde tanıttığımız kaydırmanın bire bir aynısıdır: üs almadan önce en büyük eleman olan $m = \max_i x_i$ değerini çıkarın ve sonrasında $m$ değerini geri ekleyin,

<!--en:4e5bdd13-->
Sağ taraftaki her üs pozitif olmadığından taşma imkânsızlaşır ve en büyük terim tam olarak $e^0 = 1$ olduğundan $\log 0$ değerine alt taşma önlenir. Uygulamada bu kaydırmayı kendiniz yazmanız nadiren gerekir: yerleşik log-softmax ve çapraz entropi yordamları bunu otomatik olarak uygular.

<!--en:a770a33b-->
### fp32 İçinde Biriktirme

<!--en:00adeb21-->
16 bitte biriktirilen uzun toplamlar sessizce duraksar: süregelen toplam yeterince büyüdüğünde eklenen her küçük terim yerel ızgara aralığının yarısının altına düşer ve sıfıra yuvarlanır. Aşağıda (fp16 içinde *tam* olarak temsil edilen) $2^{-10}$ değerini bir fp16 biriktiricisine ve bir fp32 biriktiricisine 4096 kez ekliyoruz:

<!--en:4a20d599-->
Tam toplam 4 değeridir ve fp32 biriktiricisi bunu tam isabetle bulur. fp16 biriktiricisi ise 2048 adımdan sonra 2 değerinde donar: 2 ile 4 arasında komşu fp16 değerleri birbirinden $2^{-9}$ uzaklıktadır; dolayısıyla $2 + 2^{-10}$ tam orta noktaya düşer ve en yakın çifte yuvarlama kuralı onu sonsuza dek 2 değerine geri çeker. Yığın ortalamaları, dönem kayıp toplamları ve normalleştirme katmanlarındaki varyans hesaplarının tümü bu tehlikeyi paylaşır; karma hassasiyet politikalarının indirgemeleri ve normalleştirmeleri fp32 biçiminde tutmasının ve 16 bitlik tensörler üzerindeki her özel indirgemenin fp32 içinde biriktirme yapması gerekmesinin nedeni budur.

<!--en:d7f562b9-->
Her üç başarısızlık kipi de aynı kökene dayanır: nihai yanıt rahatça sığsa bile bir ara büyüklüğün 16 bitlik biçimin aralığını veya hassasiyetini aşması. Karma hassasiyetin ve tf32 kipinin tasarım gereği aritmetiğin en düşük bitlerini değiştirdiğini, dolayısıyla saf fp32 ile hiçbir zaman bit bit eşleşmeyeceğini de unutmayın. Çalıştırmaların ne zaman bit bit tekrarlanabilir kılınabileceği ve bunun nasıl başarılacağı :numref:`sec_repro` konusudur.

<!--en:30ac03ff-->
## Özet

<!--en:1306b986-->
Kayan nokta biçimleri dinamik aralık (üs bitleri) ile hassasiyet (mantis bitleri) arasında ödünleşim kurar: fp16 daha ince yerel adımlar ama dar bir aralık verir (65504 üzerinde taşar ve çok küçük gradyanları alt taşırır), buna karşılık bf16 yalnızca iki ila üç ondalık basamak hassasiyetle fp32 biçiminin 8 bitlik tam üssünü korur. Ağırlıkları doğrudan 16 bitte saklamak küçük gradyan güncellemelerini yuvarlayıp silerek eğitimi durdurur; bu nedenle karma hassasiyetli eğitim, matris çarpımlarını 16 bitte çalıştırıp aktivasyonları 16 bitte saklarken fp32 ana ağırlıklarını korur ve saf bf16 ağırlıklarının geride kaldığı Fashion-MNIST MLP modelimizde fp32 doğruluğunu yakalar. fp16 kullanıldığında dinamik kayıp ölçekleme geri yayılım sırasında gradyanları alt normal ve alt taşma bölgesinden yukarı çıkarır; bf16 bu adıma hiç ihtiyaç duymaz. Son olarak, kaydırılmış log-sum-exp işlemleri ve uzun indirgemeler ile normalleştirmelerde fp32 biriktiricileri kullanarak düşük hassasiyetli kodu taşma kaynaklı NaN değerlerine karşı koruyun.

<!--en:2294243a-->
## Alıştırmalar

<!--en:cbbfb276-->
1. **Karma hassasiyet belleği.** fp32 biçiminde Adam ile eğitim parametre başına 16 bayt saklar (:numref:`sec_parameters`). `train` fonksiyonunun SGD yerine Adam kullandığını varsayalım.
    1. Çerçevenizin karma hassasiyet tarifi adımlar arasında ağırlıkları, gradyanları ve Adam'ın hareketli ortalamalarını hangi veri tipinde saklar? Karma hassasiyet parametre başına bayt sayısını azaltır mı?
    1. Her doğrusal katmanın girdisini ve logitleri saklanan aktivasyonlar olarak sayın. `train` içindeki MLP için örnek başına sayıyı fp32 biçiminde ve `train` fonksiyonunun kullandığı 16 bit biçiminde bayta dönüştürün. Hangi yığın büyüklüğünde aktivasyon tasarrufu bu MLP'nin kalıcı eğitim durumuna eşit olur?

<!--en:1619a51c-->
2. **Taşmada kayıp ölçekleme.** Dinamik kayıp ölçekleme (:numref:`subsec_loss_scaling`) altında, ölçeği geri alınmış gradyanları `inf` veya NaN içeren bir adım atlanır ve ölçek yarıya indirilir. Ardışık $N$ temiz adımdan sonra ölçek iki katına çıkarılır.
    1. Atlanan bir adım Adam'ın hareketli ortalamalarına dokunmamalıdır. Adım bunun yerine ortalamaları sonlu olmayan gradyanla güncelleseydi neyin ters gideceğini ve sonlu olmayan elemanları sıfırlarla değiştirerek güncelleseydi neyin ters gideceğini açıklayın.
    1. Ölçeğin yalnızca küçülmek yerine temiz bir adım serisinden sonra neden tekrar büyümesi gerektiğini açıklayın.
    1. Ölçek sabit bir eşiğin üzerindeyken her adımın taştığını, altındayken hiçbir adımın taşmadığını varsayalım. Ölçek dengeye oturduktan sonra adımların hangi kesri $N$ cinsinden bir fonksiyon olarak atlanır? Sabit eşik varsayımı olmadığında daha büyük bir $N$ neye mal olur?

<!--en:75c0bf01-->
3. [code] **fp16 içinde normalleştirme.** Karma hassasiyet tarifleri normalleştirme katmanlarını fp32 içinde çalıştırır. Nedenini görmek için kazancı bire ayarlanmış RMSNorm katmanını ele alın (:numref:`sec_custom_layer` bunu bir modül olarak gerçekleştirir). Bu katman $d$ genişliğindeki bir $\mathbf{x}$ girdi satırını karekök ortalama karesiyle yeniden ölçekler:

   $$\frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}},$$

   burada küçük $\epsilon$ sabiti sıfıra bölmeye karşı koruma sağlar. Elemanlarının standart sapması yaklaşık 100 olan $d = 1024$ genişliğindeki 64 satırlık bir yığın için bu ifadeyi tamamen fp16 içinde hesaplayın.
    1. İlk olarak hangi ara büyüklük `inf` olur ve katman etkilenen satırlar için ne döndürür?
    1. Kareleri tam kabul edin. Hangi girdi standart sapmasında bunların ortalaması fp16 üst sınırını aşar ve hangi standart sapmada $d$ eleman üzerindeki toplamları bu sınırı aşar?

<!--en:d15472d0-->
4. **e4m3fn biçimi.** ● `float8_e4m3fn` adlı fp8 biçiminin bir işaret biti, sapması 7 olan 4 üs biti ve 3 mantis biti vardır. `tiny` ve `eps` değerlerini türetin ve bunları fp16 ile bf16 değerleriyle karşılaştırın. `e4m3fn` adını açıklayın. Aynı bit yerleşimine sahip olup IEEE kuralını izleyen bir biçim, tamamı bir olan üssü `inf` ve NaN için ayırırdı. O biçimin en büyük sonlu değerini hesaplayın ve `float8_e4m3fn` biçiminin bunun yerine en büyük sonlu değer olan 448 sayısına nasıl ulaştığını açıklayın.

<!--en:1cacf75c-->
4. [code] **e4m3fn biçimi.** ● `torch.finfo(torch.float8_e4m3fn)` çıktısını yazdırın ve `max`, `tiny` ile `eps` değerlerini fp16 ve bf16 değerleriyle karşılaştırın. `e4m3fn` adını açıklayın. 4 bitlik üsse ve 3 bitlik mantise sahip olup IEEE kuralını izleyen bir biçim, tamamı bir olan üssü `inf` ve NaN için ayırırdı. O biçimin en büyük sonlu değerini hesaplayın ve `e4m3fn` biçiminin bunun yerine `max` olarak 448 sayısına nasıl ulaştığını açıklayın.

<!--en:7cbee749-->
4. [code] **e4m3fn biçimi.** ● `ml_dtypes.finfo(ml_dtypes.float8_e4m3fn)` çıktısını yazdırın ve `max`, `tiny` ile `eps` değerlerini fp16 ve bf16 değerleriyle karşılaştırın. `e4m3fn` adını açıklayın. 4 bitlik üsse ve 3 bitlik mantise sahip olup IEEE kuralını izleyen bir biçim, tamamı bir olan üssü `inf` ve NaN için ayırırdı. O biçimin en büyük sonlu değerini hesaplayın ve `e4m3fn` biçiminin bunun yerine `max` olarak 448 sayısına nasıl ulaştığını açıklayın.

<!--en:3e379431-->
4. [code] **e4m3fn biçimi.** ● `jnp.finfo(jnp.float8_e4m3fn)` çıktısını yazdırın ve `max`, `tiny` ile `eps` değerlerini fp16 ve bf16 değerleriyle karşılaştırın. `e4m3fn` adını açıklayın. 4 bitlik üsse ve 3 bitlik mantise sahip olup IEEE kuralını izleyen bir biçim, tamamı bir olan üssü `inf` ve NaN için ayırırdı. O biçimin en büyük sonlu değerini hesaplayın ve `e4m3fn` biçiminin bunun yerine `max` olarak 448 sayısına nasıl ulaştığını açıklayın.

<!--en:09740702-->
[Tartışmalar](https://d2l.discourse.group/t/36756)

<!--en:f531cb1a-->
Sayısal Hassasiyet ve Karma Hassasiyetli Eğitim<br>**fp32, bf16 ve fp16 karşılaştırması · güncelleme yuvarlanması · fp32 ana ağırlıkları · dinamik kayıp ölçekleme · sayısal tehlikeler**

<!--en:0fac2724-->
::: {.slide title="16 Bit Biçimler Belleği Yarıya İndirir ama İki Tehlike Getirir"}

<!--en:41974952-->
[Düşük Hassasiyet Ödünleşimi]{.kicker}

<!--en:8711c691-->
- **`fp16` içinde aralık taşması:** $300.0$ değerinin karesini almak `inf` değerine taşar ($\max = 65{,}504$).

<!--en:7016a4d2-->
- **`bf16` içinde hassasiyet yuvarlanması:** `bf16`, $300^2$ değerini sonlu tutar ($90{,}112$), ancak $1.0 + 10^{-3}$ tekrar $1.0$ değerine yuvarlanarak doğrudan 16 bit ağırlık güncellemelerini dondurur.

<!--en:df2e5164-->
::: {.slide title="Kayan Nokta Sayısının Anatomisi: Aralık ve Hassasiyet"}

<!--en:ffea472c-->
[Üs ve Mantis Bitleri]{.kicker}

<!--en:8542ff32-->
- **Üs bitleri dinamik aralığı belirler:** 8 üs biti `fp32` ve `bf16` biçimlerine aynı $\sim 10^{\pm 38}$ aralığını verirken, 5 üs biti `fp16` biçimini $65{,}504$ ile sınırlar.

<!--en:8bd06156-->
- **Mantis bitleri ($t$) bağıl hassasiyeti belirler:** Herhangi bir $[2^e, 2^{e+1})$ oktavı içinde komşu sayılar birbirinden $2^{e-t}$ uzaklıkta yer alır ($\text{eps} = 2^{-t}$).

<!--en:d4e43903-->
::: {.slide title="fp32, bf16 ve fp16 Bit Yerleşimlerinin Karşılaştırması"}

<!--en:8b8d45c5-->
[Zıt 16 Bit Bölüştürmeleri]{.kicker}

<!--en:e282682a-->
- **`bf16`, `fp32` biçimini budar:** 8 üs bitinin tamamını korumak `bf16` biçimine `fp32` ile bire bir aynı dinamik aralığı kazandırır; taşma ve alt taşmayı neredeyse 32 bit eğitimdeki kadar nadir hale getirir.

<!--en:3c2484d6-->
- **`fp16` aralık yerine mantise öncelik verir:** 10 mantis biti `bf16` biçiminden $8\times$ daha ince adımları çözer, ancak 5 bitlik üssü $65{,}504$ üzerinde taşar ve $6.1 \times 10^{-5}$ altında alt normal sayılara düşer.

<!--en:8b809e20-->
::: {.slide title="finfo ile Makine Sınırlarını Sorgulama"}

<!--en:4f57abfc-->
[Kesin Biçim Sınırları]{.kicker}

<!--en:f2f6d721-->
`max` (en büyük sonlu değer), `tiny` (en küçük pozitif normal sayı) ve `eps` ($1.0$ noktasındaki $2^{-t}$ boşluğu) değerlerini doğrudan kod içinde inceleyebiliriz:

<!--en:553ffcb8-->
- **Derin öğrenmede aralık neden hassasiyete üstün gelir:** Aktivasyonlar ve gradyanlar katmanlar boyunca birçok büyüklük mertebesine yayılır; aralığın tükenmesi değerleri `inf` veya $0$ yaparken daha kaba bir mantis yalnızca hafif bir nicemleme gürültüsü ekler.

<!--en:da9caba3-->
::: {.slide title="16 Bit Ağırlıklar Eğitimi Neden Durdurur: Küçük Güncelleme Yuvarlanması"}

<!--en:1500c236-->
[Parametre Güncellemesi Yutulma Tuzağı]{.kicker}

<!--en:8ed7d580-->
- **Ana ağırlıklar kuralı:** $w = 1.0$ yakınında `bf16` aralığı 1 üzerinde $2^{-7} \approx 0.0078$ (altında bunun yarısı) olduğundan, `fp32` içinde biriktirilmediği sürece $0.0039$ altındaki her artış ($0.0020$ altındaki her azalış) tekrar $1.0$ değerine döner.

<!--en:1f640abd-->
::: {.slide title="Karışık İşlenenler İçin Veri Tipi Yükseltme Kuralları" except="tensorflow"}

<!--en:c7c4bdbe-->
[Karışık İşlenenli Aritmetik]{.kicker}

<!--en:afcbf4d4-->
- Farklı kayan nokta genişliklerini birleştirmek daha geniş biçime yükseltir (`fp16 + fp32 -> fp32`, `fp16 + bf16 -> fp32`); dolayısıyla araya karışan tek bir `fp32` tamponu 16 bitlik bir geçişi bozar:

<!--en:5fcfa4be-->
::: {.slide title="TensorFlow İçinde Açık Veri Tipi Kontrolü" only="tensorflow"}

<!--en:c7c4bdbe-2-->
[Karışık İşlenenli Aritmetik]{.kicker}

<!--en:a4aab688-->
- TensorFlow örtük veri tipleri arası yükseltmeyi reddeder (`InvalidArgumentError`) ve açık `tf.cast` dönüşümü gerektirir:

<!--en:12bf018f-->
::: {.slide title="Modeli 16 Bite Dönüştürmek Çıkarım Belleğini Yarıya İndirir"}

<!--en:3189d5d0-->
[Tüm Modelde Veri Tipi Dönüşümü]{.kicker}

<!--en:6d9a7fc1-->
- Parametreleri 16 bite dönüştürmek için durum ağacını dolaşmak ağırlık belleğini yarıya indirir (`814,120 B -> 407,060 B`).

<!--en:2925cdc0-->
::: {.slide title="Her Parametreyi 16 Bite Dönüştürme"}

<!--en:3189d5d0-2-->
[Tüm Modelde Veri Tipi Dönüşümü]{.kicker}

<!--en:a0480104-->
::: {.slide title="Karma Hassasiyet: fp32 Ana Ağırlıkları + 16 Bit Hesaplama"}

<!--en:5effde73-->
[AMP Eğitim Döngüsü]{.kicker}

<!--en:ebbff779-->
**Karma hassasiyetli eğitim** (Micikevicius vd., 2018) hesaplama hassasiyetini saklama hassasiyetinden ayırır:

<!--en:3d0aa97c-->
1. **Hesaplama için dönüştürün:** İleri ve geri matris çarpımları ile aktivasyon saklama için `fp32` ana ağırlıklarını `bf16` (veya `fp16`) biçimine dönüştürün.

<!--en:825ea479-->
2. **`fp32` içinde indirgeyin:** Kayıp fonksiyonlarını, softmax işlemlerini ve katman normalleştirmelerini `fp32` biçiminde hesaplayın.

<!--en:aa571651-->
3. **`fp32` içinde güncelleyin:** Gradyanları (ve Adam'ın `fp32` biçimindeki $\mathbf{m}, \mathbf{v}$ momentlerini) doğrudan `fp32` ana ağırlıklarına uygulayın.

<!--en:4a26b7c3-->
::: {.slide title="Dört Satır Kodla Karma Hassasiyeti Etkinleştirme"}

<!--en:c5230a82-->
[Çerçeve Autocast ve Politikaları]{.kicker}

<!--en:7bfb304a-->
Bir hassasiyet politikası veya bağlam yöneticisi, 16 bit aktivasyonlar üretirken ağırlıkları `fp32` içinde tutar:

<!--en:cc2647a3-->
::: {.slide title="Saf bf16 Ağırlıkları Duraksar; Karma Hassasiyet fp32 ile Eşleşir"}

<!--en:80ef6c1b-->
[Fashion-MNIST Eğitim Karşılaştırması]{.kicker}

<!--en:a56529a7-->
Özdeş Fashion-MNIST MLP modellerini üç hassasiyet kipinde $\eta = 0.01$ ile $1{,}000$ SGD adımı boyunca eğitmek, `fp32` ana ağırlıklarının neden vazgeçilmez olduğunu gösterir:

<!--en:491c1167-->
- **`bf16` güncellemelerinin %90'ı kaybolur:** Saf `bf16` ağırlıklarıyla ilk katman güncellemelerinin yaklaşık $90\%$ kadarı yerel `bf16` aralığının yarısının altına düşer ve $1{,}000$ adım sonunda kaybı $\sim 1.15$ düzeyinde bırakır; karma hassasiyet ise `fp32` ($\sim 0.85$) eğrisini neredeyse üst üste izler.

<!--en:aa5d80c8-->
::: {.slide title="Karma Hassasiyet Neden 128 GB Durağan Tabanı Korur?"}

<!--en:a8221560-->
[Eğitim ve Çıkarım Belleği]{.kicker}

<!--en:d5d18fe7-->
- **Durağan eğitim tabanı `128 GB` kalır:** Karma hassasiyet `fp32` ana ağırlıklarını (`32 GB`), `fp32` gradyanlarını (`32 GB`) ve `fp32` Adam $\mathbf{m}, \mathbf{v}$ momentlerini (`64 GB`) korumak zorundadır; ileri geçişin 16 bitlik değerleri bunlardan dönüştürülür.

<!--en:9ee3131d-->
- **Karma hassasiyetin kazandığı yer:** Dinamik **ileri geçiş aktivasyon belleğini** yarıya indirir ve Tensor Core matris çarpımı işleme hızını iki katına çıkarır.

<!--en:5123d8cd-->
::: {.slide title="fp16 İçinde Gradyan Alt Taşmasını Ölçme"}

<!--en:b7a98ba1-->
[fp16 Neden Kayıp Ölçeklemeye İhtiyaç Duyar?]{.kicker}

<!--en:c6973b6f-->
::: {.slide title="fp16 İçinde Gradyan Alt Taşması ve Dinamik Kayıp Ölçekleme"}

<!--en:b7a98ba1-2-->
[fp16 Neden Kayıp Ölçeklemeye İhtiyaç Duyar?]{.kicker}

<!--en:cce47e23-->
- **Gradyanların üçte biri alt normal sayılara düşer:** Ölçeklenmemiş durumda (`scale 1`), sıfırdan farklı ilk katman gradyanlarının yaklaşık üçte biri $2^{-14}$ altına düşer ve $\sim 0.1\text{--}0.2\%$ kadarı sıfıra yuvarlanır.

<!--en:8fe130bd-->
- **Kayıp ölçekleme ($S = 2^{16}$):** Geri yayılımdan önce kaybı $S$ ile çarpmak bunların tamamını güvenli biçimde normal `fp16` aralığına çıkarır.

<!--en:fae3259d-->
::: {.slide title="Uygulamada Otomatik Dinamik Kayıp Ölçekleme" only="pytorch,tensorflow"}

<!--en:fa9956b9-->
[GradScaler ve LossScaleOptimizer]{.kicker}

<!--en:f35fd1f7-->
- **Dinamik kayıp ölçekleme** büyük bir $S$ ölçek çarpanıyla başlar, bir `inf`/`NaN` gradyanı göründüğünde optimize edici adımını atlayıp $S$ değerini yarıya indirir ve temiz bir seriden sonra $S$ değerini iki katına çıkarır:

<!--en:a10ccbab-->
::: {.slide title="Ne Zaman bf16, fp16 veya TF32 Kullanılmalı?"}

<!--en:3a5b3b6f-->
[Donanım Hassasiyeti Seçim Rehberi]{.kicker}

<!--en:cd9709ea-->
- **`bfloat16` karma hassasiyet (Ampere/Hopper/TPU varsayılanı):** `fp32` ana ağırlıkları + **kayıp ölçekleme gerektirmeyen** `bf16` hesaplama.

<!--en:6061c698-->
- **`float16` karma hassasiyet + `GradScaler` (Volta/Turing GPU'lar):** 5 bitlik üsten kaynaklanan gradyan alt taşmasını önler.

<!--en:297bb0cd-->
- **TensorFloat-32 (`TF32`) matematik kipi:** İç matris çarpımı girdilerini 10 mantis bitine yuvarlarken `fp32` tensörleri üzerinde çalışır.

<!--en:0492b1a7-->
::: {.slide title="Sayısal Tehlikeler: Taşmadan NaN Değerine ve Log-Sum-Exp"}

<!--en:e0801be8-->
[16 Bit Aralığını Koruma]{.kicker}

<!--en:cbb4411b-->
- **Kaydırılmış Log-Sum-Exp:** Üs almadan önce $m = \max_i x_i$ çıkarmak, $e^{12} \approx 163{,}000 > 65{,}504$ ara değerinin `inf` ve `NaN` üretmesini önler.

<!--en:cf57fcb3-->
::: {.slide title="Sayısal Tehlike: Süregelen Toplamlar 16 Bitte Duraksar"}

<!--en:e5c2ed8c-->
[İndirgemeleri fp32 İçinde Biriktirme]{.kicker}

<!--en:60c4ba08-->
- $2$ ile $4$ arasında komşu `fp16` sayıları $2^{-9}$ aralıklıdır, bu yüzden $2 + 2^{-10}$ sonsuza dek $2.0$ değerine geri yuvarlanır; toplamları ve normalleştirmeleri her zaman `fp32` içinde biriktirin.

<!--en:07f63548-->
::: {.slide title="Kavram Kontrolü: Kayan Nokta Biçimleri ve Karma Hassasiyet"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:01f25877-->
Şu üç sayısal hassasiyet sorusunu elle çözün:

<!--en:27d0c9af-->
1. `bfloat16` biçiminde (7 mantis biti), $[512, 1024)$ aralığındaki komşu temsil edilebilir sayılar arasındaki ızgara aralığı nedir ve `bf16(1000.0) + bf16(1.0)` neye eşit olur?

<!--en:961ae03f-->
2. Bir gradyan elemanının büyüklüğü $g = 2 \times 10^{-6}$ olsun. Ölçeklenmemiş `fp16` içinde (`tiny` $= 6.1 \times 10^{-5}$, en küçük alt normal $= 6.0 \times 10^{-8}$), $g$ normal mi, alt normal mi yoksa sıfır mıdır? $S = 2^{16}$ ile ölçeklendiğinde ne olur?

<!--en:7ef24957-->
3. Dinamik kayıp ölçekleme $t$ adımında bir `inf` gradyanıyla karşılaştığında, `inf` elemanını sıfırlamak yerine neden Adam'ın $\mathbf{m}$ ve $\mathbf{v}$ momentlerini güncellemeyi atlamalıdır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:c4dd3a33-->
1. **Aralık $2^{9 - 7} = 4.0$ olduğundan $1000.0 + 1.0 = 1000.0$ olur:** $512 = 2^9$ olduğu için komşu `bf16` değerleri birbirinden $4$ birim uzaktadır; $1$ birimlik artış yarım ızgara adımından ($2.0$) küçüktür ve kaybolur.

<!--en:fc70e501-->
2. **Ölçeklenmemişken alt normal (yaklaşık $\sim 5$ bit hassasiyet kalır); ölçeklendiğinde normal:** $S \cdot g = 65{,}536 \times 2 \times 10^{-6} \approx 0.131$ değeri tam 10 bit `fp16` hassasiyetini geri kazandırır.

<!--en:97f83244-->
3. **$\mathbf{m}, \mathbf{v}$ momentlerini `inf` ile güncellemek Adam durumunu kalıcı olarak `NaN` değerleriyle zehirler**; `inf` yerine $0$ koymak ise en büyük gradyanlı parametrelerin hareketli moment geçmişini bozar.

<!--en:8ca49a5e-->
::: {.slide title="Özet: Sayısal Biçimler ve Karma Hassasiyet"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:a2e07a05-->
- **Biçim ödünleşimleri:** `fp32` ($1+8+23$) ana ağırlıkları, Adam momentlerini ve indirgemeleri tutar; `bf16` ($1+8+7$) kayıp ölçekleme olmadan `fp32` aralığını yakalar; `fp16` ($1+5+10$) dinamik kayıp ölçekleme $S \cdot L$ gerektirir.

<!--en:bcd05c66-->
- **Karma hassasiyet (AMP):** Matris çarpımları ve aktivasyonlar için `fp32` ana ağırlıklarını 16 bite dönüştürerek aktivasyon belleğini yarıya indirirken `fp32` yakınsamasını yakalar.

<!--en:d0162d32-->
- **Kararlı indirgemeler:** Taşmayı ve süregelen toplam duraksamasını önlemek için kaydırılmış `logsumexp` ve `fp32` biriktiricileri kullanın.
